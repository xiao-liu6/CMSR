"""M3-SVFM: full-rank, multimodal singular-value fine-tuning.

This module fixes the optimization and capacity limitations of the original
M3-FCSVM prototype while keeping M3 independent from prompt selection,
prototype banks, routing, and M1/M2 fusion.

The pretrained linear layer is left intact.  A forward hook adds exactly

    x V diag(s - s0) U^T

for ``W = U diag(s0) V^T``.  Therefore ``s == s0`` is an exact identity
initialization, but gradients are taken directly with respect to the singular
values rather than through a bounded, near-zero relative residual.

For BiomedCLIP, all Q/K/V/O and both MLP projections in all image and text
Transformer layers are supported.  The timm image encoder's combined QKV
matrix is decomposed into three independent matrices, matching the 110,592
core singular-value parameters of the published CLIP-SVD configuration.

The C3/C4 frequency branches remain available for checkpoint-compatible
ablations. C5 conditions selected deep spectral residuals on multi-layer patch
tokens and learns a bounded error-risk score. C6 removes C5's multiplicative
scale/risk bottleneck and adds stop-gradient class evidence to the patch
conditioner. C7 retains that representation branch but replaces the unstable
student-side margin target with a static confusion-pair rescue objective and a
one-sided non-regression constraint. C8 fixes C7's relative-margin target: a
static error must now cross the decision boundary and reach a positive margin,
while non-regression is applied only to confident, sufficiently separated
static predictions. Its auxiliary gradients are routed only to dynamic
parameters by the trainer, keeping Static-SVF as an identifiable main branch.
C9 replaces the shared direct gate with a pair-conditioned mixture of
orthogonal spectral bases. Its conditioner uses the frozen top-1/top-2 text
feature difference as a query over selected multi-layer patch tokens, so the
dynamic executor receives the confusion direction at inference rather than
only through a training loss.
C10 returns to C8's more stable single-basis executor and adds a learned
error-risk gate attenuated by static confidence. Its boundary objective can
upweight configured diagnostic classes while strengthening non-focus
non-regression, providing a dataset-configurable safeguard without M1/M2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

def frequency_band_energy(
    images: Tensor,
    low_boundary: float = 0.15,
    high_boundary: float = 0.35,
    eps: float = 1.0e-6,
) -> Tensor:
    """Return deterministic low/mid/high 2-D Fourier energy ratios.

    The spatial mean is removed so the low-frequency statistic is not merely
    an image-brightness measurement.  Radius is normalized by the largest
    representable 2-D frequency, hence both boundaries lie in ``(0, 1)``.
    Frequency extraction is performed in float32 for AMP/fp16 stability.
    """

    if images.ndim != 4:
        raise ValueError(
            f"expected images with shape [batch, channels, height, width], "
            f"got {tuple(images.shape)}"
        )
    if not 0.0 < low_boundary < high_boundary < 1.0:
        raise ValueError("frequency boundaries must satisfy 0 < low < high < 1")

    x = images.detach().float().mean(dim=1)
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    spectrum = torch.fft.rfft2(x, norm="ortho")
    power = spectrum.real.square() + spectrum.imag.square()

    height, width = x.shape[-2:]
    fy = torch.fft.fftfreq(height, device=x.device, dtype=x.dtype)
    fx = torch.fft.rfftfreq(width, device=x.device, dtype=x.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    radius = radius / math.sqrt(0.5)

    low_mask = radius < low_boundary
    mid_mask = (radius >= low_boundary) & (radius < high_boundary)
    high_mask = radius >= high_boundary
    masks = torch.stack((low_mask, mid_mask, high_mask), dim=0).to(power.dtype)

    band_energy = torch.einsum("bhw,khw->bk", power, masks)
    total = band_energy.sum(dim=-1, keepdim=True).clamp_min(eps)
    ratios = band_energy / total
    # Square root spreads the strongly low-frequency-skewed simplex while
    # preserving ordering and bounded inputs for the tiny gate network.
    return ratios.clamp_min(eps).sqrt()





@dataclass(frozen=True)
class SVFMConfig:
    """Configuration for versioned M3-SVFM C3-C10 ablations."""

    variant: str = "c3"
    image_layer_indices: Tuple[int, ...] = tuple(range(12))
    text_layer_indices: Tuple[int, ...] = tuple(range(12))
    adapt_qkv: bool = True
    adapt_attention_output: bool = True
    adapt_mlp_input: bool = True
    adapt_mlp_output: bool = True
    frequency_conditioning: bool = True
    frequency_hidden_dim: int = 16
    frequency_groups: int = 8
    conditional_layer_indices: Tuple[int, ...] = (8, 9, 10, 11)
    descriptor_layer_indices: Tuple[int, ...] = (3, 7, 11)
    conditional_qkv_components: Tuple[int, ...] = (2,)
    conditional_attention_output: bool = True
    conditional_mlp_input: bool = False
    conditional_mlp_output: bool = True
    conditional_init_scale: float = 1.0e-2
    conditional_max_relative_scale: float = 5.0e-2
    spectral_basis_count: int = 4
    basis_orthogonality_weight: float = 1.0e-2
    safe_gate_floor: float = 0.10
    safe_gate_uncertainty_weight: float = 0.50
    focus_class_indices: Tuple[int, ...] = ()
    focus_rescue_weight: float = 2.0
    nonfocus_protection_weight: float = 2.0
    low_frequency_boundary: float = 0.15
    high_frequency_boundary: float = 0.35
    max_conditional_risk: float = 0.25
    min_conditional_risk: float = 0.05
    confidence_threshold: float = 0.70
    preservation_temperature: float = 1.0
    preservation_weight: float = 0.10
    consistency_weight: float = 0.01
    consistency_noise_std: float = 0.01
    token_topk_fraction: float = 0.125
    hard_residual_weight: float = 0.25
    margin_weight: float = 0.10
    margin_target: float = 0.25
    risk_supervision_weight: float = 0.05
    spectral_l2_weight: float = 0.0
    conditional_l2_weight: float = 1.0e-4
    # Support-calibrated Static-SVF (SC-SVF). Disabled by default so all
    # historical Static-SVF experiments and checkpoints keep their structure.
    selection_enabled: bool = False
    selection_score: str = "support_rms"
    budget_ratio: float = 1.0
    budget_scope: str = "global"
    calibration_views: int = 4
    selection_seed: int = 1
    selection_manifest: str = ""
    vc_hsvf_enabled: bool = False
    vc_hsvf_band_enabled: bool = True
    vc_hsvf_bands: int = 4
    vc_hsvf_ratio: float = 0.20
    vc_hsvf_views: int = 3
    vc_hsvf_seed: int = 1
    vc_hsvf_manifest: str = ""
    csst_enabled: bool = False
    csst_method: str = "transfer"
    csst_rank: int = 8
    csst_splits: int = 4
    csst_views: int = 1
    csst_seed: int = 1
    csst_manifest: str = ""
    eps: float = 1.0e-6

    def validate(self) -> None:
        variants = {"c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10"}
        if self.variant not in variants:
            raise ValueError(
                "SVFM variant must be c3, c4, c5, c6, c7, c8, c9, or c10"
            )
        if not self.image_layer_indices or not self.text_layer_indices:
            raise ValueError("SVFM requires non-empty image and text layer sets")
        if min(self.image_layer_indices) < 0 or min(self.text_layer_indices) < 0:
            raise ValueError("SVFM layer indices must be zero-based non-negative values")
        if not (
            self.adapt_qkv
            or self.adapt_attention_output
            or self.adapt_mlp_input
            or self.adapt_mlp_output
        ):
            raise ValueError("SVFM requires at least one adapted projection")
        if self.frequency_hidden_dim < 1 or self.frequency_groups < 1:
            raise ValueError("SVFM frequency dimensions must be positive")
        if self.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"} and self.frequency_conditioning:
            if not self.conditional_layer_indices:
                raise ValueError(
                    "C4/C5/C6/C7/C8/C9 requires non-empty conditional layer indices"
                )
            if min(self.conditional_layer_indices) < 0:
                raise ValueError("conditional layer indices must be non-negative")
            if not set(self.conditional_layer_indices).issubset(
                self.image_layer_indices
            ):
                raise ValueError(
                    "conditional layers must be included in image layer indices"
                )
            if any(index not in {0, 1, 2} for index in self.conditional_qkv_components):
                raise ValueError("conditional QKV components must contain only 0, 1, 2")
            if not (
                self.conditional_qkv_components
                or self.conditional_attention_output
                or self.conditional_mlp_input
                or self.conditional_mlp_output
            ):
                raise ValueError(
                    "C4/C5/C6/C7/C8/C9 requires at least one conditional projection"
                )
            if self.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
                if not self.descriptor_layer_indices:
                    raise ValueError("C5/C6/C7/C8/C9 requires descriptor layer indices")
                if min(self.descriptor_layer_indices) < 0:
                    raise ValueError("descriptor layer indices must be non-negative")
                if not set(self.descriptor_layer_indices).issubset(
                    self.image_layer_indices
                ):
                    raise ValueError(
                        "descriptor layers must be included in image layer indices"
                    )
        if self.conditional_init_scale < 0.0:
            raise ValueError("conditional_init_scale must be non-negative")
        if self.conditional_max_relative_scale <= 0.0:
            raise ValueError("conditional_max_relative_scale must be positive")
        if self.spectral_basis_count < 1:
            raise ValueError("spectral_basis_count must be positive")
        if self.variant == "c9" and self.spectral_basis_count > self.frequency_groups:
            raise ValueError("C9 spectral_basis_count cannot exceed frequency_groups")
        if self.basis_orthogonality_weight < 0.0:
            raise ValueError("basis_orthogonality_weight must be non-negative")
        if not 0.0 <= self.safe_gate_floor <= 1.0:
            raise ValueError("safe_gate_floor must be in [0, 1]")
        if not 0.0 <= self.safe_gate_uncertainty_weight <= 1.0:
            raise ValueError("safe_gate_uncertainty_weight must be in [0, 1]")
        if any(index < 0 for index in self.focus_class_indices):
            raise ValueError("focus_class_indices must be non-negative")
        if self.focus_rescue_weight < 1.0 or self.nonfocus_protection_weight < 1.0:
            raise ValueError("C10 focus/protection weights must be at least 1")
        if not (
            0.0
            < self.low_frequency_boundary
            < self.high_frequency_boundary
            < 1.0
        ):
            raise ValueError("frequency boundaries must satisfy 0 < low < high < 1")
        if self.spectral_l2_weight < 0.0 or self.conditional_l2_weight < 0.0:
            raise ValueError("SVFM loss weights must be non-negative")
        if not 0.0 <= self.max_conditional_risk <= 1.0:
            raise ValueError("max_conditional_risk must be in [0, 1]")
        if not 0.0 <= self.min_conditional_risk <= self.max_conditional_risk:
            raise ValueError(
                "min_conditional_risk must be in [0, max_conditional_risk]"
            )
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if self.preservation_temperature <= 0.0:
            raise ValueError("preservation_temperature must be positive")
        if self.preservation_weight < 0.0 or self.consistency_weight < 0.0:
            raise ValueError("C4 auxiliary loss weights must be non-negative")
        if self.consistency_noise_std < 0.0:
            raise ValueError("consistency_noise_std must be non-negative")
        if not 0.0 < self.token_topk_fraction <= 1.0:
            raise ValueError("token_topk_fraction must be in (0, 1]")
        if min(
            self.hard_residual_weight,
            self.margin_weight,
            self.margin_target,
            self.risk_supervision_weight,
        ) < 0.0:
            raise ValueError(
                "C5/C6/C7/C8/C9 loss weights and margin target must be non-negative"
            )
        if self.selection_enabled:
            if self.variant != "c3" or self.frequency_conditioning:
                raise ValueError(
                    "support-calibrated selection requires static C3 SVF "
                    "(VARIANT c3 and FREQUENCY_CONDITIONING False)"
                )
            if self.selection_score not in {
                "support_rms",
                "raw_gradient",
                "magnitude",
                "random",
            }:
                raise ValueError(
                    "selection_score must be support_rms, raw_gradient, "
                    "magnitude, or random"
                )
            if not 0.0 <= self.budget_ratio <= 1.0:
                raise ValueError("budget_ratio must be in [0, 1]")
            if self.budget_scope not in {"global", "per_tower"}:
                raise ValueError("budget_scope must be global or per_tower")
            if self.calibration_views < 1:
                raise ValueError("calibration_views must be positive")
        if self.vc_hsvf_enabled:
            if self.variant != "c3" or self.frequency_conditioning:
                raise ValueError("VC-HSVF requires static C3 SVF")
            if self.selection_enabled:
                raise ValueError("VC-HSVF and SC-SVF selection are mutually exclusive")
            if self.vc_hsvf_bands < 1:
                raise ValueError("VC-HSVF band count must be positive")
            if not 0.0 <= self.vc_hsvf_ratio <= 1.0:
                raise ValueError("VC-HSVF residual ratio must be in [0, 1]")
            if not self.vc_hsvf_band_enabled and self.vc_hsvf_ratio == 0.0:
                raise ValueError("VC-HSVF must enable a band gain or residual")
            if not 1 <= self.vc_hsvf_views <= 3:
                raise ValueError("VC-HSVF supports 1 to 3 deterministic weak views")
        if self.csst_enabled:
            if self.variant != "c3" or self.frequency_conditioning:
                raise ValueError("CSST-SVF requires static C3 SVF")
            if self.selection_enabled or self.vc_hsvf_enabled:
                raise ValueError("CSST-SVF, SC-SVF and VC-HSVF are mutually exclusive")
            if self.csst_method not in {"transfer", "gradient", "random"}:
                raise ValueError("CSST method must be transfer, gradient, or random")
            if min(self.csst_rank, self.csst_splits, self.csst_views) < 1:
                raise ValueError("CSST rank, splits, and views must be positive")

    @property
    def descriptor_dim(self) -> int:
        return 12 if self.variant == "c4" else 3


def _thin_svd(weight: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute a deterministic float32 thin SVD away from accelerator memory."""

    with torch.no_grad():
        u, s, vh = torch.linalg.svd(
            weight.detach().float().cpu(), full_matrices=False
        )
    dtype = weight.dtype
    return u.to(dtype=dtype), s.to(dtype=dtype), vh.to(dtype=dtype)


def _group_index(rank: int, groups: int) -> Tensor:
    groups = min(int(groups), int(rank))
    return torch.div(
        torch.arange(rank) * groups,
        rank,
        rounding_mode="floor",
    ).clamp_max(groups - 1)


def _group_initial_scale(
    singular_values: Tensor,
    group_index: Tensor,
    groups: int,
    ratio: float,
) -> Tensor:
    values = []
    for group in range(groups):
        selected = singular_values[group_index == group]
        values.append(selected.abs().mean() * ratio)
    return torch.stack(values)


def _orthogonal_spectral_bases(count: int, groups: int) -> Tensor:
    """Return deterministic orthonormal DCT-II directions."""

    if count < 1 or count > groups:
        raise ValueError("spectral basis count must be in [1, groups]")
    positions = torch.arange(groups, dtype=torch.float32) + 0.5
    rows = []
    for index in range(count):
        row = torch.cos(math.pi * float(index) * positions / float(groups))
        rows.append(F.normalize(row, dim=0))
    return torch.stack(rows)


def confusion_pair_objective(
    logits: Tensor,
    static_logits: Tensor,
    labels: Tensor,
    *,
    gain_target: float,
    temperature: float = 0.10,
) -> Tuple[Tensor, Tensor]:
    """Return a stable rescue loss and a one-sided non-regression loss.

    The static branch chooses the most competitive wrong class once.  Keeping
    that competitor fixed avoids the discontinuous target switching of a
    student-side argmax and gives C7 an explicit class-pair direction.  Only
    static errors and low-margin samples receive the positive gain target.
    Correct samples additionally receive a one-sided constraint: the dynamic
    branch may improve their margin but is penalized when it reduces it.
    """

    if logits.ndim != 2 or static_logits.shape != logits.shape:
        raise ValueError("dynamic and static logits must have matching [B, C] shape")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have shape [B]")
    if logits.shape[1] < 2:
        zero = logits.sum() * 0.0
        return zero, zero
    if gain_target < 0.0 or temperature <= 0.0:
        raise ValueError("gain_target must be non-negative and temperature positive")

    static = static_logits.float().detach()
    student = logits.float()
    class_mask = F.one_hot(labels, num_classes=logits.shape[1]).bool()
    static_competitor = static.masked_fill(
        class_mask, torch.finfo(static.dtype).min
    ).argmax(dim=1)
    row = torch.arange(labels.shape[0], device=labels.device)
    static_pair_margin = static[row, labels] - static[row, static_competitor]
    student_pair_margin = student[row, labels] - student[row, static_competitor]

    static_correct = static.argmax(dim=1) == labels
    boundary = (~static_correct) | (static_pair_margin < float(gain_target))
    if boundary.any():
        deficit = (
            static_pair_margin[boundary]
            + float(gain_target)
            - student_pair_margin[boundary]
        )
        rescue = F.softplus(deficit / float(temperature)).mean() * float(
            temperature
        )
    else:
        rescue = student_pair_margin.sum() * 0.0

    student_other = student.masked_fill(
        class_mask, torch.finfo(student.dtype).min
    ).amax(dim=1)
    static_other = static.masked_fill(
        class_mask, torch.finfo(static.dtype).min
    ).amax(dim=1)
    student_margin = student[row, labels] - student_other
    static_margin = static[row, labels] - static_other
    if static_correct.any():
        non_regression = F.relu(
            static_margin[static_correct] - student_margin[static_correct]
        ).mean()
    else:
        non_regression = student_margin.sum() * 0.0
    return rescue, non_regression


def selective_boundary_objective(
    logits: Tensor,
    static_logits: Tensor,
    labels: Tensor,
    *,
    target_margin: float,
    confidence_threshold: float,
    temperature: float = 0.10,
    rescue_weights: Optional[Tensor] = None,
    protection_weights: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """C8 boundary-crossing rescue with selective non-regression.

    C7 asks for a *relative* margin gain.  For a confidently wrong static
    prediction that target can remain negative and therefore cannot guarantee
    a decision-boundary crossing.  C8 instead assigns every static error (and
    every correct but low-margin case) the same absolute positive target.

    Protection is deliberately disjoint from rescue: only static-correct
    samples whose confidence and margin already exceed the configured
    thresholds receive the one-sided non-regression loss.  The two returned
    fractions make this routing observable in training logs.
    """

    if logits.ndim != 2 or static_logits.shape != logits.shape:
        raise ValueError("dynamic and static logits must have matching [B, C] shape")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have shape [B]")
    if logits.shape[1] < 2:
        zero = logits.sum() * 0.0
        return zero, zero, zero.detach(), zero.detach()
    if target_margin < 0.0 or temperature <= 0.0:
        raise ValueError("target_margin must be non-negative and temperature positive")
    if not 0.0 < confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be in (0, 1]")
    for name, weights in (
        ("rescue_weights", rescue_weights),
        ("protection_weights", protection_weights),
    ):
        if weights is not None and weights.shape != labels.shape:
            raise ValueError(f"{name} must have shape [B]")

    static = static_logits.float().detach()
    student = logits.float()
    class_mask = F.one_hot(labels, num_classes=logits.shape[1]).bool()
    static_competitor = static.masked_fill(
        class_mask, torch.finfo(static.dtype).min
    ).argmax(dim=1)
    row = torch.arange(labels.shape[0], device=labels.device)
    static_pair_margin = static[row, labels] - static[row, static_competitor]
    student_pair_margin = student[row, labels] - student[row, static_competitor]
    static_confidence = static.softmax(dim=1).amax(dim=1)
    static_correct = static.argmax(dim=1) == labels

    rescue_mask = (~static_correct) | (static_pair_margin < float(target_margin))
    protected_mask = (
        static_correct
        & (static_confidence >= float(confidence_threshold))
        & (static_pair_margin >= float(target_margin))
    )

    if rescue_mask.any():
        deficit = float(target_margin) - student_pair_margin[rescue_mask]
        per_sample_rescue = F.softplus(deficit / float(temperature)) * float(
            temperature
        )
        if rescue_weights is None:
            rescue = per_sample_rescue.mean()
        else:
            weights = rescue_weights[rescue_mask].float().detach()
            rescue = (per_sample_rescue * weights).sum() / weights.sum().clamp_min(
                1.0e-6
            )
    else:
        rescue = student_pair_margin.sum() * 0.0

    if protected_mask.any():
        per_sample_protection = F.relu(
            static_pair_margin[protected_mask]
            - student_pair_margin[protected_mask]
        )
        if protection_weights is None:
            non_regression = per_sample_protection.mean()
        else:
            weights = protection_weights[protected_mask].float().detach()
            non_regression = (
                per_sample_protection * weights
            ).sum() / weights.sum().clamp_min(1.0e-6)
    else:
        non_regression = student_pair_margin.sum() * 0.0

    return (
        rescue,
        non_regression,
        rescue_mask.float().mean().detach(),
        protected_mask.float().mean().detach(),
    )


def safe_dynamic_gate(
    static_probabilities: Tensor,
    risk_fraction: Tensor,
    *,
    confidence_threshold: float,
    floor: float,
    uncertainty_weight: float,
) -> Tensor:
    """C10 inference gate combining learned error risk and static uncertainty.

    The gate is label-free and therefore identical during training and
    inference. High static confidence attenuates the learned risk rather than
    hard-disabling it, so confidently wrong samples can still be rescued.
    """

    if static_probabilities.ndim != 2:
        raise ValueError("static_probabilities must have shape [B, C]")
    if risk_fraction.shape != static_probabilities.shape[:1]:
        raise ValueError("risk_fraction must have shape [B]")
    if not 0.0 < confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be in (0, 1]")
    if not 0.0 <= floor <= 1.0 or not 0.0 <= uncertainty_weight <= 1.0:
        raise ValueError("gate floor and uncertainty weight must be in [0, 1]")

    confidence = static_probabilities.float().amax(dim=1).detach()
    class_count = static_probabilities.shape[1]
    chance = 1.0 / float(max(1, class_count))
    denominator = max(float(confidence_threshold) - chance, 1.0e-6)
    uncertainty = (
        (float(confidence_threshold) - confidence) / denominator
    ).clamp(0.0, 1.0)
    attenuation = (1.0 - float(uncertainty_weight)) + float(
        uncertainty_weight
    ) * uncertainty
    score = risk_fraction.float().clamp(0.0, 1.0) * attenuation
    return float(floor) + (1.0 - float(floor)) * score


def spectral_spatial_descriptor(
    images: Tensor,
    low_boundary: float = 0.15,
    high_boundary: float = 0.35,
    eps: float = 1.0e-6,
) -> Tensor:
    """Return a compact multi-scale spectrum, contrast, and edge descriptor."""

    global_bands = frequency_band_energy(
        images,
        low_boundary=low_boundary,
        high_boundary=high_boundary,
        eps=eps,
    )
    height, width = images.shape[-2:]
    if height < 2 or width < 2:
        raise ValueError("spectral-spatial descriptor requires at least 2x2 images")
    h_mid, w_mid = height // 2, width // 2
    quadrants = (
        images[..., :h_mid, :w_mid],
        images[..., :h_mid, w_mid:],
        images[..., h_mid:, :w_mid],
        images[..., h_mid:, w_mid:],
    )
    local = torch.stack(
        [
            frequency_band_energy(
                item,
                low_boundary=low_boundary,
                high_boundary=high_boundary,
                eps=eps,
            )
            for item in quadrants
        ],
        dim=1,
    )
    local_mean = local.mean(dim=1)
    local_std = local.std(dim=1, unbiased=False)

    gray = images.detach().float().mean(dim=1)
    contrast = gray.std(dim=(-2, -1), unbiased=False).clamp_min(eps)
    grad_x = gray[..., 1:] - gray[..., :-1]
    grad_y = gray[..., 1:, :] - gray[..., :-1, :]
    edge_mean = 0.5 * (
        grad_x.abs().mean(dim=(-2, -1))
        + grad_y.abs().mean(dim=(-2, -1))
    )
    edge_rms = torch.sqrt(
        0.5
        * (
            grad_x.square().mean(dim=(-2, -1))
            + grad_y.square().mean(dim=(-2, -1))
        )
        + eps
    )
    spatial = torch.stack(
        (contrast, edge_mean / contrast, edge_rms / contrast), dim=1
    )
    return torch.cat((global_bands, local_mean, local_std, spatial), dim=1)


class _FrequencyConditioner(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        parameter = next(self.parameters())
        return self.net(features.to(device=parameter.device, dtype=parameter.dtype))


class _PatchTokenConditioner(nn.Module):
    """Pool diagnostic tokens and optional class evidence into a condition.

    C5 uses only the patch-token summary.  C6/C7/C8 additionally project the
    frozen/static branch posterior.  This gives the hypernetwork an explicit
    semantic direction while leaving the classifier and prompt unchanged.
    """

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int,
        layer_count: int,
        topk_fraction: float,
        class_count: Optional[int] = None,
        pair_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.layer_count = int(layer_count)
        self.topk_fraction = float(topk_fraction)
        self.token_norm = nn.LayerNorm(token_dim)
        self.token_projection = nn.Linear(token_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim * self.layer_count),
            nn.Linear(2 * hidden_dim * self.layer_count, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.risk_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.risk_head.weight)
        nn.init.zeros_(self.risk_head.bias)

        self.class_count = int(class_count) if class_count is not None else 0
        self.pair_dim = int(pair_dim) if pair_dim is not None else 0
        if self.class_count > 0:
            self.semantic_projection = nn.Sequential(
                nn.LayerNorm(self.class_count),
                nn.Linear(self.class_count, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
            self.semantic_fusion = nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.semantic_projection = None
            self.semantic_fusion = None
        if self.pair_dim > 0:
            self.pair_projection = nn.Sequential(
                nn.LayerNorm(self.pair_dim),
                nn.Linear(self.pair_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
            self.pair_fusion = nn.Sequential(
                nn.LayerNorm(3 * hidden_dim),
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.pair_projection = None
            self.pair_fusion = None

    def forward(
        self,
        token_features: Sequence[Tensor],
        class_probabilities: Optional[Tensor] = None,
        pair_features: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if len(token_features) != self.layer_count:
            raise ValueError(
                f"expected {self.layer_count} token layers, got {len(token_features)}"
            )
        summaries = []
        parameter = next(self.parameters())
        pair_query = None
        if self.pair_projection is not None:
            if pair_features is None:
                raise ValueError("C9 conditioning requires pair text features")
            if pair_features.ndim != 2 or pair_features.shape[1] != self.pair_dim:
                raise ValueError(
                    "pair feature shape mismatch: "
                    f"expected [B, {self.pair_dim}], got {tuple(pair_features.shape)}"
                )
            pair_query = self.pair_projection(
                pair_features.to(device=parameter.device, dtype=parameter.dtype)
            )
        for tokens in token_features:
            if tokens.ndim != 3:
                raise ValueError(
                    f"C5/C6/C7/C8/C9 token features must be [B, N, D], got {tuple(tokens.shape)}"
                )
            tokens = tokens.to(device=parameter.device, dtype=parameter.dtype)
            patches = tokens[:, 1:] if tokens.shape[1] > 1 else tokens
            normalized = self.token_norm(patches)
            projected = F.gelu(self.token_projection(normalized))
            mean_pool = projected.mean(dim=1)
            saliency = (
                normalized - normalized.mean(dim=1, keepdim=True)
            ).square().mean(dim=-1)
            count = max(
                1,
                min(
                    patches.shape[1],
                    int(math.ceil(patches.shape[1] * self.topk_fraction)),
                ),
            )
            indices = saliency.topk(count, dim=1).indices
            selected = projected.gather(
                1,
                indices.unsqueeze(-1).expand(-1, -1, projected.shape[-1]),
            )
            if pair_query is None:
                diagnostic_pool = selected.mean(dim=1)
            else:
                attention = torch.softmax(
                    (selected * pair_query.unsqueeze(1)).sum(dim=-1)
                    / math.sqrt(float(selected.shape[-1])),
                    dim=1,
                )
                diagnostic_pool = (
                    attention.unsqueeze(-1) * selected
                ).sum(dim=1)
            summaries.extend((mean_pool, diagnostic_pool))
        condition = self.fusion(torch.cat(summaries, dim=1))
        if self.semantic_projection is not None:
            if class_probabilities is None:
                raise ValueError(
                    "C6/C7/C8 semantic conditioning requires class probabilities"
                )
            if class_probabilities.ndim != 2 or class_probabilities.shape[1] != self.class_count:
                raise ValueError(
                    "class probability shape mismatch: "
                    f"expected [B, {self.class_count}], got "
                    f"{tuple(class_probabilities.shape)}"
                )
            probabilities = class_probabilities.to(
                device=parameter.device, dtype=parameter.dtype
            )
            semantic = self.semantic_projection(probabilities)
            if self.pair_fusion is None:
                condition = self.semantic_fusion(
                    torch.cat((condition, semantic), dim=1)
                )
            else:
                condition = self.pair_fusion(
                    torch.cat((condition, semantic, pair_query), dim=1)
                )
        risk_fraction = torch.sigmoid(self.risk_head(condition)).squeeze(1)
        return condition, risk_fraction


class SVFLinearAdapter(nn.Module):
    """Exact singular-value update attached to one ``nn.Linear`` output."""

    def __init__(
        self,
        weight: Tensor,
        *,
        conditional: bool,
        condition_dim: int,
        groups: int,
        conditional_init_scale: float,
        conditional_max_relative_scale: Optional[float] = None,
        direct_conditional: bool = False,
        spectral_basis_count: int = 1,
        preferred_batch_dim: int = 0,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        u, s, vh = _thin_svd(weight)
        rank = int(s.numel())
        groups = min(int(groups), rank)
        indices = _group_index(rank, groups)

        self.register_buffer("left_vectors", u)
        self.register_buffer("right_vectors_t", vh)
        self.register_buffer("initial_singular_values", s)
        self.register_buffer("group_index", indices)
        self.singular_values = nn.Parameter(s.detach().float().clone())
        self.vc_hsvf = None
        self.register_buffer("csst_basis", torch.empty(0), persistent=False)
        self.register_parameter("csst_coefficients", None)
        # Non-persistent indices are serialized in the separate selection
        # manifest. Keeping them out of the legacy state_dict preserves exact
        # compatibility while selection is disabled.
        self.register_buffer(
            "selected_indices", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.register_parameter("selected_singular_values", None)
        self.preferred_batch_dim = int(preferred_batch_dim)
        self.eps = float(eps)
        self._condition: Optional[Tensor] = None
        self._risk: Optional[Tensor] = None
        self._hook_handle = None
        self.conditional = bool(conditional)
        # ``direct_conditional`` is meaningful only for adapters which
        # actually own a conditioner/gate.  C6 is passed at attach time for
        # every selected projection (including static text projections), so
        # keeping this flag true on a non-conditional adapter would make the
        # regularizer dereference a missing gate head.
        self.direct_conditional = bool(direct_conditional and self.conditional)
        self.spectral_basis_count = (
            int(spectral_basis_count) if self.direct_conditional else 1
        )
        if self.conditional:
            initial_group_scale = _group_initial_scale(
                s.float(), indices, groups, conditional_init_scale
            )
            if self.direct_conditional:
                self.register_parameter("conditional_group_scale", None)
            else:
                self.conditional_group_scale = nn.Parameter(initial_group_scale)
            if conditional_max_relative_scale is None:
                scale_limit = torch.empty(0)
            else:
                scale_limit = _group_initial_scale(
                    s.float(), indices, groups, conditional_max_relative_scale
                )
            self.register_buffer("conditional_group_scale_limit", scale_limit)
            if self.spectral_basis_count > 1:
                self.spectral_bases = nn.Parameter(
                    _orthogonal_spectral_bases(
                        self.spectral_basis_count, groups
                    )
                )
                gate_outputs = self.spectral_basis_count
            else:
                self.register_parameter("spectral_bases", None)
                gate_outputs = groups
            self.gate_head = nn.Linear(condition_dim, gate_outputs)
            # tanh(0) is exactly zero, preserving the pretrained forward.
            # The non-zero group scale gives gate_head a first-order gradient.
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
        else:
            self.register_buffer("conditional_group_scale_limit", torch.empty(0))
            self.register_parameter("conditional_group_scale", None)
            self.register_parameter("spectral_bases", None)
            self.gate_head = None

    def set_condition(
        self,
        condition: Optional[Tensor],
        risk: Optional[Tensor] = None,
    ) -> None:
        self._condition = condition
        self._risk = risk

    def full_singular_values(self) -> Tensor:
        """Return the differentiable full spectrum in its original shape."""

        if self.vc_hsvf is not None:
            return self.vc_hsvf(self.initial_singular_values)
        if self.csst_coefficients is not None:
            shift = self.csst_basis @ self.csst_coefficients
            return self.initial_singular_values.float() + shift.view_as(self.initial_singular_values)
        if self.selected_singular_values is None:
            return self.singular_values
        values = self.initial_singular_values.detach().float().flatten().clone()
        values = values.index_copy(
            0,
            self.selected_indices.to(values.device),
            self.selected_singular_values,
        )
        return values.view_as(self.initial_singular_values)

    def select_singular_values(self, indices: Tensor) -> None:
        """Replace the full parameter with the chosen trainable coordinates."""
        if self.vc_hsvf is not None:
            raise RuntimeError("VC-HSVF already owns this spectrum")

        if self.selected_singular_values is not None:
            raise RuntimeError("SVF spectral selection has already been applied")
        indices = torch.as_tensor(indices, dtype=torch.long).flatten()
        total = int(self.initial_singular_values.numel())
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= total
        ):
            raise ValueError("selected singular-value index is out of range")
        if int(torch.unique(indices).numel()) != int(indices.numel()):
            raise ValueError("selected singular-value indices must be unique")
        indices = indices.sort().values.to(self.initial_singular_values.device)
        full = self.full_singular_values().detach().float().flatten()
        selected = full.index_select(0, indices).clone()
        self.singular_values = None
        self.selected_indices = indices
        self.selected_singular_values = nn.Parameter(selected)

    def install_csst_basis(self, basis: Tensor) -> None:
        if self.vc_hsvf is not None or self.selected_singular_values is not None:
            raise RuntimeError("CSST basis conflicts with another spectral parameterization")
        if self.csst_coefficients is not None:
            raise RuntimeError("CSST basis already installed")
        basis = torch.as_tensor(basis, dtype=torch.float32, device=self.initial_singular_values.device)
        if basis.ndim != 2 or basis.shape[0] != self.initial_singular_values.numel() or basis.shape[1] < 1:
            raise ValueError("CSST basis shape mismatch")
        if not torch.isfinite(basis).all():
            raise ValueError("non-finite CSST basis")
        gram = basis.T @ basis
        torch.testing.assert_close(gram, torch.eye(basis.shape[1], device=basis.device), rtol=1e-3, atol=1e-3)
        self.csst_basis = basis.detach().clone()
        self.csst_coefficients = nn.Parameter(torch.zeros(basis.shape[1], device=basis.device))
        self.singular_values = None

    def core_parameter(self) -> nn.Parameter:
        if self.vc_hsvf is not None:
            return self.vc_hsvf.band_gain
        if self.csst_coefficients is not None:
            return self.csst_coefficients
        parameter = (
            self.selected_singular_values
            if self.selected_singular_values is not None
            else self.singular_values
        )
        if parameter is None:
            raise RuntimeError("SVF adapter has no spectral parameter")
        return parameter

    def core_parameter_count(self) -> int:
        if self.vc_hsvf is not None:
            return self.vc_hsvf.trainable_parameter_count()
        return int(self.core_parameter().numel())

    def _task_shift(self, device, dtype) -> Tensor:
        return (
            self.full_singular_values().to(device=device, dtype=dtype)
            - self.initial_singular_values.to(device=device, dtype=dtype)
        )

    def _conditional_shift(self, reference: Tensor) -> Optional[Tensor]:
        if not self.conditional or self._condition is None:
            return None
        gate = torch.tanh(self.gate_head(self._condition))
        gate = gate.to(device=reference.device, dtype=reference.dtype)
        if self.direct_conditional:
            if self.conditional_group_scale_limit.numel() == 0:
                raise RuntimeError("direct conditional SVF requires a scale limit")
            limit = self.conditional_group_scale_limit.to(
                device=reference.device, dtype=reference.dtype
            ).clamp_min(self.eps)
            if self.spectral_bases is None:
                direction = gate
            else:
                bases = F.normalize(
                    self.spectral_bases.float(), dim=1
                ).to(device=gate.device, dtype=gate.dtype)
                direction = torch.tanh(gate @ bases)
            group_shift = direction * limit.unsqueeze(0)
            return group_shift.index_select(1, self.group_index)
        scale = self.conditional_group_scale.to(
            device=reference.device, dtype=reference.dtype
        )
        if self.conditional_group_scale_limit.numel() > 0:
            limit = self.conditional_group_scale_limit.to(
                device=reference.device, dtype=reference.dtype
            ).clamp_min(self.eps)
            scale = limit * torch.tanh(scale / limit)
        group_shift = gate * scale.unsqueeze(0)
        if self._risk is not None:
            risk = self._risk.to(device=reference.device, dtype=reference.dtype)
            group_shift = group_shift * risk.reshape(-1, 1)
        return group_shift.index_select(1, self.group_index)

    def _broadcast_conditional(self, shift: Tensor, hidden: Tensor) -> Tensor:
        batch_size = int(shift.shape[0])
        preferred = self.preferred_batch_dim
        if preferred >= hidden.ndim - 1 or hidden.shape[preferred] != batch_size:
            candidates = [
                dim
                for dim in range(hidden.ndim - 1)
                if hidden.shape[dim] == batch_size
            ]
            if not candidates:
                raise RuntimeError(
                    "cannot locate SVFM batch dimension: "
                    f"hidden={tuple(hidden.shape)}, batch={batch_size}"
                )
            preferred = candidates[0]
        shape = [1] * hidden.ndim
        shape[preferred] = batch_size
        shape[-1] = shift.shape[-1]
        return shift.view(shape)

    def hook(self, _module: nn.Module, inputs, output: Tensor) -> Tensor:
        if not isinstance(output, Tensor):
            raise TypeError("SVFM linear hooks require tensor outputs")
        x = inputs[0]
        vh = self.right_vectors_t.to(device=x.device, dtype=x.dtype)
        u = self.left_vectors.to(device=x.device, dtype=x.dtype)
        hidden = F.linear(x, vh)
        shift = self._task_shift(hidden.device, hidden.dtype)
        conditional = self._conditional_shift(hidden)
        if conditional is not None:
            shift = shift + self._broadcast_conditional(conditional, hidden)
        residual = F.linear(hidden * shift, u)
        return output + residual.to(device=output.device, dtype=output.dtype)

    def relative_shift_penalty(self) -> Tensor:
        initial = self.initial_singular_values.float()
        shift = self.full_singular_values().float() - initial
        # By orthogonal invariance this is exactly the squared relative
        # Frobenius change of the reconstructed weight. Element-wise division
        # is deliberately avoided because near-zero tail singular values make
        # that statistic arbitrarily large despite a small matrix update.
        return shift.square().sum() / initial.square().sum().clamp_min(self.eps)

    def conditional_penalty(self) -> Tensor:
        if self.direct_conditional and self.gate_head is not None:
            return self.gate_head.weight.float().square().mean()
        if self.conditional_group_scale is None:
            return self.core_parameter().new_zeros(())
        initial = self.initial_singular_values.float().abs().mean().clamp_min(self.eps)
        return (self.conditional_group_scale.float() / initial).square().mean()

    def basis_orthogonality_penalty(self) -> Tensor:
        if self.spectral_bases is None:
            return self.core_parameter().new_zeros(())
        bases = F.normalize(self.spectral_bases.float(), dim=1)
        gram = bases @ bases.t()
        identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        return (gram - identity).square().mean()

    @torch.no_grad()
    def shift_statistics(self) -> Tuple[Tensor, Tensor]:
        initial = self.initial_singular_values.float()
        shift = self.full_singular_values().float() - initial
        energy_ratio = shift.norm() / initial.norm().clamp_min(self.eps)
        return energy_ratio, energy_ratio


class SVFQKVAdapter(nn.Module):
    """Three independent SVF decompositions for timm's combined QKV layer."""

    def __init__(
        self,
        weight: Tensor,
        *,
        conditional: bool,
        condition_dim: int,
        groups: int,
        conditional_init_scale: float,
        conditional_max_relative_scale: Optional[float] = None,
        direct_conditional: bool = False,
        spectral_basis_count: int = 1,
        conditional_components: Sequence[int] = (0, 1, 2),
        preferred_batch_dim: int = 0,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if weight.shape[0] % 3 != 0:
            raise ValueError("combined QKV output dimension must be divisible by three")
        decompositions = [_thin_svd(chunk) for chunk in weight.chunk(3, dim=0)]
        ranks = {int(item[1].numel()) for item in decompositions}
        if len(ranks) != 1:
            raise ValueError("Q/K/V projections must have equal SVD ranks")
        rank = ranks.pop()
        groups = min(int(groups), rank)
        indices = _group_index(rank, groups)

        self.register_buffer("left_vectors", torch.stack([item[0] for item in decompositions]))
        self.register_buffer("right_vectors_t", torch.stack([item[2] for item in decompositions]))
        initial = torch.stack([item[1] for item in decompositions])
        self.register_buffer("initial_singular_values", initial)
        self.register_buffer("group_index", indices)
        self.singular_values = nn.Parameter(initial.detach().float().clone())
        self.vc_hsvf = None
        self.register_buffer("csst_basis", torch.empty(0), persistent=False)
        self.register_parameter("csst_coefficients", None)
        self.register_buffer(
            "selected_indices", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.register_parameter("selected_singular_values", None)
        self.preferred_batch_dim = int(preferred_batch_dim)
        self.eps = float(eps)
        self._condition: Optional[Tensor] = None
        self._risk: Optional[Tensor] = None
        self._hook_handle = None
        self.conditional = bool(conditional)
        self.direct_conditional = bool(direct_conditional and self.conditional)
        self.spectral_basis_count = (
            int(spectral_basis_count) if self.direct_conditional else 1
        )
        if self.conditional:
            components = tuple(int(value) for value in conditional_components)
            if not components or any(value not in {0, 1, 2} for value in components):
                raise ValueError("conditional QKV components must be a subset of 0, 1, 2")
            self.register_buffer(
                "conditional_components",
                torch.tensor(components, dtype=torch.long),
            )
            initial_scales = [
                _group_initial_scale(
                    initial[index].float(), indices, groups, conditional_init_scale
                )
                for index in components
            ]
            if self.direct_conditional:
                self.register_parameter("conditional_group_scale", None)
            else:
                self.conditional_group_scale = nn.Parameter(
                    torch.stack(initial_scales)
                )
            if conditional_max_relative_scale is None:
                scale_limit = torch.empty(0)
            else:
                scale_limit = torch.stack(
                    [
                        _group_initial_scale(
                            initial[index].float(),
                            indices,
                            groups,
                            conditional_max_relative_scale,
                        )
                        for index in components
                    ]
                )
            self.register_buffer("conditional_group_scale_limit", scale_limit)
            if self.spectral_basis_count > 1:
                initial_bases = _orthogonal_spectral_bases(
                    self.spectral_basis_count, groups
                )
                self.spectral_bases = nn.Parameter(
                    initial_bases.unsqueeze(0).repeat(len(components), 1, 1)
                )
                gate_outputs = len(components) * self.spectral_basis_count
            else:
                self.register_parameter("spectral_bases", None)
                gate_outputs = len(components) * groups
            self.gate_head = nn.Linear(condition_dim, gate_outputs)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
        else:
            self.register_buffer(
                "conditional_components",
                torch.empty(0, dtype=torch.long),
            )
            self.register_parameter("conditional_group_scale", None)
            self.register_parameter("spectral_bases", None)
            self.register_buffer("conditional_group_scale_limit", torch.empty(0))
            self.gate_head = None

    def set_condition(
        self,
        condition: Optional[Tensor],
        risk: Optional[Tensor] = None,
    ) -> None:
        self._condition = condition
        self._risk = risk

    def full_singular_values(self) -> Tensor:
        """Return the differentiable full Q/K/V spectra."""

        if self.vc_hsvf is not None:
            return self.vc_hsvf(self.initial_singular_values)
        if self.csst_coefficients is not None:
            shift = self.csst_basis @ self.csst_coefficients
            return self.initial_singular_values.float() + shift.view_as(self.initial_singular_values)
        if self.selected_singular_values is None:
            return self.singular_values
        values = self.initial_singular_values.detach().float().flatten().clone()
        values = values.index_copy(
            0,
            self.selected_indices.to(values.device),
            self.selected_singular_values,
        )
        return values.view_as(self.initial_singular_values)

    def select_singular_values(self, indices: Tensor) -> None:
        if self.vc_hsvf is not None:
            raise RuntimeError("VC-HSVF already owns this spectrum")
        if self.selected_singular_values is not None:
            raise RuntimeError("SVF spectral selection has already been applied")
        indices = torch.as_tensor(indices, dtype=torch.long).flatten()
        total = int(self.initial_singular_values.numel())
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= total
        ):
            raise ValueError("selected QKV singular-value index is out of range")
        if int(torch.unique(indices).numel()) != int(indices.numel()):
            raise ValueError("selected QKV singular-value indices must be unique")
        indices = indices.sort().values.to(self.initial_singular_values.device)
        full = self.full_singular_values().detach().float().flatten()
        selected = full.index_select(0, indices).clone()
        self.singular_values = None
        self.selected_indices = indices
        self.selected_singular_values = nn.Parameter(selected)

    def install_csst_basis(self, basis: Tensor) -> None:
        if self.vc_hsvf is not None or self.selected_singular_values is not None:
            raise RuntimeError("CSST basis conflicts with another spectral parameterization")
        if self.csst_coefficients is not None:
            raise RuntimeError("CSST basis already installed")
        basis = torch.as_tensor(basis, dtype=torch.float32, device=self.initial_singular_values.device)
        if basis.ndim != 2 or basis.shape[0] != self.initial_singular_values.numel() or basis.shape[1] < 1:
            raise ValueError("CSST basis shape mismatch")
        if not torch.isfinite(basis).all():
            raise ValueError("non-finite CSST basis")
        gram = basis.T @ basis
        torch.testing.assert_close(gram, torch.eye(basis.shape[1], device=basis.device), rtol=1e-3, atol=1e-3)
        self.csst_basis = basis.detach().clone()
        self.csst_coefficients = nn.Parameter(torch.zeros(basis.shape[1], device=basis.device))
        self.singular_values = None

    def core_parameter(self) -> nn.Parameter:
        if self.vc_hsvf is not None:
            return self.vc_hsvf.band_gain
        if self.csst_coefficients is not None:
            return self.csst_coefficients
        parameter = (
            self.selected_singular_values
            if self.selected_singular_values is not None
            else self.singular_values
        )
        if parameter is None:
            raise RuntimeError("SVF QKV adapter has no spectral parameter")
        return parameter

    def core_parameter_count(self) -> int:
        if self.vc_hsvf is not None:
            return self.vc_hsvf.trainable_parameter_count()
        return int(self.core_parameter().numel())

    def _broadcast(self, shift: Tensor, hidden: Tensor) -> Tensor:
        batch_size = int(shift.shape[0])
        dim = self.preferred_batch_dim
        if dim >= hidden.ndim - 1 or hidden.shape[dim] != batch_size:
            candidates = [
                index
                for index in range(hidden.ndim - 1)
                if hidden.shape[index] == batch_size
            ]
            if not candidates:
                raise RuntimeError("cannot locate SVFM QKV batch dimension")
            dim = candidates[0]
        shape = [1] * hidden.ndim
        shape[dim] = batch_size
        shape[-1] = shift.shape[-1]
        return shift.view(shape)

    def hook(self, _module: nn.Module, inputs, output: Tensor) -> Tensor:
        x = inputs[0]
        full_singular_values = self.full_singular_values()
        condition_shift = None
        if self.conditional and self._condition is not None:
            groups = int(self.group_index.max().item()) + 1
            component_count = int(self.conditional_components.numel())
            gate_width = (
                self.spectral_basis_count
                if self.spectral_bases is not None
                else groups
            )
            gate = torch.tanh(self.gate_head(self._condition)).view(
                -1, component_count, gate_width
            )
            if self.direct_conditional:
                if self.conditional_group_scale_limit.numel() == 0:
                    raise RuntimeError(
                        "direct conditional QKV requires a scale limit"
                    )
                limit = self.conditional_group_scale_limit.to(
                    device=gate.device, dtype=gate.dtype
                ).clamp_min(self.eps)
                if self.spectral_bases is None:
                    direction = gate
                else:
                    bases = F.normalize(
                        self.spectral_bases.float(), dim=2
                    ).to(device=gate.device, dtype=gate.dtype)
                    direction = torch.tanh(
                        torch.einsum("bck,ckg->bcg", gate, bases)
                    )
                condition_shift = direction * limit.unsqueeze(0)
            else:
                scale = self.conditional_group_scale.to(gate.device, gate.dtype)
                if self.conditional_group_scale_limit.numel() > 0:
                    limit = self.conditional_group_scale_limit.to(
                        device=gate.device, dtype=gate.dtype
                    ).clamp_min(self.eps)
                    scale = limit * torch.tanh(scale / limit)
                condition_shift = gate * scale.unsqueeze(0)
            condition_shift = condition_shift.index_select(2, self.group_index)
            if self._risk is not None and not self.direct_conditional:
                risk = self._risk.to(device=gate.device, dtype=gate.dtype)
                condition_shift = condition_shift * risk.reshape(-1, 1, 1)

        residuals = []
        for index in range(3):
            vh = self.right_vectors_t[index].to(device=x.device, dtype=x.dtype)
            u = self.left_vectors[index].to(device=x.device, dtype=x.dtype)
            hidden = F.linear(x, vh)
            shift = (
                full_singular_values[index].to(hidden.device, hidden.dtype)
                - self.initial_singular_values[index].to(hidden.device, hidden.dtype)
            )
            if condition_shift is not None:
                matches = (self.conditional_components == index).nonzero(
                    as_tuple=False
                )
                if matches.numel() > 0:
                    component = int(matches[0, 0].item())
                    shift = shift + self._broadcast(
                        condition_shift[:, component], hidden
                    )
            residuals.append(F.linear(hidden * shift, u))
        residual = torch.cat(residuals, dim=-1)
        return output + residual.to(device=output.device, dtype=output.dtype)

    def relative_shift_penalty(self) -> Tensor:
        initial = self.initial_singular_values.float()
        shift = self.full_singular_values().float() - initial
        return shift.square().sum() / initial.square().sum().clamp_min(self.eps)

    def conditional_penalty(self) -> Tensor:
        if self.direct_conditional and self.gate_head is not None:
            return self.gate_head.weight.float().square().mean()
        if self.conditional_group_scale is None:
            return self.core_parameter().new_zeros(())
        initial = self.initial_singular_values.float().abs().mean().clamp_min(self.eps)
        return (self.conditional_group_scale.float() / initial).square().mean()

    def basis_orthogonality_penalty(self) -> Tensor:
        if self.spectral_bases is None:
            return self.core_parameter().new_zeros(())
        bases = F.normalize(self.spectral_bases.float(), dim=2)
        gram = torch.matmul(bases, bases.transpose(1, 2))
        identity = torch.eye(
            gram.shape[-1], device=gram.device, dtype=gram.dtype
        ).unsqueeze(0)
        return (gram - identity).square().mean()

    @torch.no_grad()
    def shift_statistics(self) -> Tuple[Tensor, Tensor]:
        initial = self.initial_singular_values.float()
        shift = self.full_singular_values().float() - initial
        energy_ratio = shift.norm() / initial.norm().clamp_min(self.eps)
        return energy_ratio, energy_ratio


SVF_ADAPTER_TYPES = (SVFLinearAdapter, SVFQKVAdapter)


def _attach_adapter(linear: nn.Linear, adapter: nn.Module) -> None:
    if hasattr(linear, "_svfm_adapter"):
        raise RuntimeError("an SVFM adapter is already attached to this linear layer")
    linear.add_module("_svfm_adapter", adapter)
    adapter._hook_handle = linear.register_forward_hook(adapter.hook)


def _validate_indices(indices: Sequence[int], count: int, branch: str) -> None:
    invalid = [index for index in indices if index >= count]
    if invalid:
        raise ValueError(
            f"SVFM {branch} layer indices {invalid} exceed a {count}-layer encoder"
        )


def attach_biomedclip_svfm(
    biomedclip_model: nn.Module,
    config: SVFMConfig,
) -> Dict[str, int]:
    """Attach full multimodal SVF hooks to an owned BiomedCLIP model."""

    config.validate()
    visual_blocks = biomedclip_model.visual.trunk.blocks
    text_layers = biomedclip_model.text.transformer.encoder.layer
    _validate_indices(config.image_layer_indices, len(visual_blocks), "image")
    _validate_indices(config.text_layer_indices, len(text_layers), "text")

    if config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}:
        _validate_indices(
            config.conditional_layer_indices,
            len(visual_blocks),
            "conditional image",
        )
    if config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
        _validate_indices(
            config.descriptor_layer_indices,
            len(visual_blocks),
            "descriptor image",
        )

    target_specs: List[Tuple[str, nn.Linear, bool, bool, int, str]] = []
    for index in config.image_layer_indices:
        block = visual_blocks[index]
        if config.adapt_qkv:
            target_specs.append(
                (f"visual.{index}.qkv", block.attn.qkv, True, True, index, "qkv")
            )
        if config.adapt_attention_output:
            target_specs.append(
                (f"visual.{index}.o", block.attn.proj, False, True, index, "o")
            )
        if config.adapt_mlp_input:
            target_specs.append(
                (f"visual.{index}.mlp_in", block.mlp.fc1, False, True, index, "mlp_in")
            )
        if config.adapt_mlp_output:
            target_specs.append(
                (f"visual.{index}.mlp_out", block.mlp.fc2, False, True, index, "mlp_out")
            )

    for index in config.text_layer_indices:
        layer = text_layers[index]
        if config.adapt_qkv:
            target_specs.extend(
                (
                    (f"text.{index}.q", layer.attention.self.query, False, False, index, "q"),
                    (f"text.{index}.k", layer.attention.self.key, False, False, index, "k"),
                    (f"text.{index}.v", layer.attention.self.value, False, False, index, "v"),
                )
            )
        if config.adapt_attention_output:
            target_specs.append(
                (f"text.{index}.o", layer.attention.output.dense, False, False, index, "o")
            )
        if config.adapt_mlp_input:
            target_specs.append(
                (f"text.{index}.mlp_in", layer.intermediate.dense, False, False, index, "mlp_in")
            )
        if config.adapt_mlp_output:
            target_specs.append(
                (f"text.{index}.mlp_out", layer.output.dense, False, False, index, "mlp_out")
            )

    visual_adapters = 0
    text_adapters = 0
    core_parameters = 0
    # Gate Linear constructors consume RNG even though their final layers are
    # zero-initialized. Isolate that implementation detail from the experiment
    # sampler and augmentation streams.
    with torch.random.fork_rng(devices=[]):
        for _name, linear, is_qkv, is_visual, layer_index, projection in target_specs:
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"SVFM target {_name} is not nn.Linear")
            if config.variant == "c3":
                conditional = config.frequency_conditioning and is_visual
            else:
                projection_enabled = {
                    "qkv": bool(config.conditional_qkv_components),
                    "o": config.conditional_attention_output,
                    "mlp_in": config.conditional_mlp_input,
                    "mlp_out": config.conditional_mlp_output,
                }.get(projection, False)
                conditional = (
                    config.frequency_conditioning
                    and is_visual
                    and layer_index in config.conditional_layer_indices
                    and projection_enabled
                )
            kwargs = dict(
                conditional=conditional,
                condition_dim=config.frequency_hidden_dim,
                groups=config.frequency_groups,
                conditional_init_scale=config.conditional_init_scale,
                conditional_max_relative_scale=(
                    config.conditional_max_relative_scale
                    if config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}
                    else None
                ),
                direct_conditional=config.variant in {"c6", "c7", "c8", "c9", "c10"},
                spectral_basis_count=(
                    config.spectral_basis_count if config.variant == "c9" else 1
                ),
                preferred_batch_dim=0,
                eps=config.eps,
            )
            adapter = (
                SVFQKVAdapter(
                    linear.weight,
                    conditional_components=(
                        config.conditional_qkv_components
                        if config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}
                        else (0, 1, 2)
                    ),
                    **kwargs,
                )
                if is_qkv
                else SVFLinearAdapter(linear.weight, **kwargs)
            )
            # A canonical identifier decouples selection manifests from outer
            # wrappers (training, Full, and MRVA expose the same encoder under
            # different Python module paths).
            adapter.spectral_name = _name
            _attach_adapter(linear, adapter)
            core_parameters += int(adapter.core_parameter_count())
            if is_visual:
                visual_adapters += 1
            else:
                text_adapters += 1

    return {
        "visual_adapters": visual_adapters,
        "text_adapters": text_adapters,
        "core_singular_values": core_parameters,
    }


def iter_svfm_adapters(module: nn.Module) -> Iterable[nn.Module]:
    seen = set()
    for child in module.modules():
        if isinstance(child, SVF_ADAPTER_TYPES) and id(child) not in seen:
            seen.add(id(child))
            yield child


class SVFMVisualEncoder(nn.Module):
    """Image wrapper that supplies frequency context to visual SVF adapters."""

    def __init__(
        self,
        visual_encoder: nn.Module,
        config: SVFMConfig,
        class_count: Optional[int] = None,
        pair_dim: Optional[int] = None,
    ):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.config = config
        with torch.random.fork_rng(devices=[]):
            if config.frequency_conditioning and config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
                token_dim = int(
                    visual_encoder.trunk.blocks[0].attn.qkv.in_features
                )
                self.conditioner = _PatchTokenConditioner(
                    token_dim=token_dim,
                    hidden_dim=config.frequency_hidden_dim,
                    layer_count=len(config.descriptor_layer_indices),
                    topk_fraction=config.token_topk_fraction,
                    class_count=(
                        class_count if config.variant in {"c6", "c7", "c8", "c9", "c10"} else None
                    ),
                    pair_dim=(pair_dim if config.variant == "c9" else None),
                )
            elif config.frequency_conditioning:
                self.conditioner = _FrequencyConditioner(
                    config.descriptor_dim,
                    config.frequency_hidden_dim,
                )
            else:
                self.conditioner = None
        self._visual_adapters = tuple(iter_svfm_adapters(visual_encoder))
        self._external_risk: Optional[Tensor] = None
        self._external_condition: Optional[Tensor] = None

    def frequency_features(self, images: Tensor) -> Tensor:
        if self.config.variant == "c4":
            return spectral_spatial_descriptor(
                images,
                low_boundary=self.config.low_frequency_boundary,
                high_boundary=self.config.high_frequency_boundary,
                eps=self.config.eps,
            )
        return frequency_band_energy(
            images,
            low_boundary=self.config.low_frequency_boundary,
            high_boundary=self.config.high_frequency_boundary,
            eps=self.config.eps,
        )

    def set_external_risk(self, risk: Optional[Tensor]) -> None:
        self._external_risk = risk

    def set_external_condition(self, condition: Optional[Tensor]) -> None:
        self._external_condition = condition

    def _set_condition(
        self,
        condition: Optional[Tensor],
        risk: Optional[Tensor] = None,
    ) -> None:
        for adapter in self._visual_adapters:
            adapter.set_condition(condition, risk)

    def forward_static(self, images: Tensor):
        """Run the learned static SVF branch with dynamic shifts disabled."""

        self._set_condition(None, None)
        try:
            return self.visual_encoder(images)
        finally:
            self._set_condition(None, None)

    def capture_static_tokens(
        self,
        images: Tensor,
    ) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        """Run static SVF while collecting selected intermediate patch tokens."""

        captures: Dict[int, Tensor] = {}
        handles = []

        def capture(index):
            def hook(_module, _inputs, output):
                value = output[0] if isinstance(output, (tuple, list)) else output
                if not isinstance(value, Tensor):
                    raise TypeError(
                        "C5/C6/C7/C8/C9 descriptor hooks require tensor block outputs"
                    )
                captures[index] = value.detach()

            return hook

        blocks = self.visual_encoder.trunk.blocks
        for index in self.config.descriptor_layer_indices:
            handles.append(blocks[index].register_forward_hook(capture(index)))
        try:
            output = self.forward_static(images)
        finally:
            for handle in handles:
                handle.remove()
        missing = [
            index
            for index in self.config.descriptor_layer_indices
            if index not in captures
        ]
        if missing:
            raise RuntimeError(f"C5/C6/C7/C8/C9 failed to capture token layers {missing}")
        return output, tuple(
            captures[index] for index in self.config.descriptor_layer_indices
        )

    def condition_from_tokens(
        self,
        token_features: Sequence[Tensor],
        class_probabilities: Optional[Tensor] = None,
        pair_features: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if (
            self.config.variant not in {"c5", "c6", "c7", "c8", "c9", "c10"}
            or self.conditioner is None
        ):
            raise RuntimeError(
                "patch-token conditioning is available only in C5/C6/C7/C8/C9"
            )
        return self.conditioner(
            token_features,
            class_probabilities,
            pair_features=pair_features,
        )

    def condition_consistency_loss(
        self,
        images: Tensor,
        token_features: Optional[Sequence[Tensor]] = None,
        clean_condition: Optional[Tensor] = None,
        class_probabilities: Optional[Tensor] = None,
        pair_features: Optional[Tensor] = None,
    ) -> Tensor:
        if (
            self.conditioner is None
            or self.config.consistency_noise_std == 0.0
        ):
            return images.new_zeros(())
        if self.config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
            if token_features is None or clean_condition is None:
                raise ValueError(
                    "C5/C6/C7/C8/C9 consistency requires tokens and clean condition"
                )
            rng_devices = []
            if images.is_cuda:
                device_index = images.device.index
                if device_index is None:
                    device_index = torch.cuda.current_device()
                rng_devices = [device_index]
            with torch.random.fork_rng(devices=rng_devices):
                perturbed = []
                for tokens in token_features:
                    patches = tokens[:, 1:] if tokens.shape[1] > 1 else tokens
                    center = patches.mean(dim=1, keepdim=True)
                    probability = min(0.5, 5.0 * self.config.consistency_noise_std)
                    mask = torch.rand(
                        patches.shape[:2],
                        device=patches.device,
                    ) < probability
                    changed = torch.where(mask.unsqueeze(-1), center, patches)
                    if tokens.shape[1] > 1:
                        changed = torch.cat((tokens[:, :1], changed), dim=1)
                    perturbed.append(changed)
            noisy, _ = self.condition_from_tokens(
                perturbed,
                class_probabilities=class_probabilities,
                pair_features=pair_features,
            )
            return F.mse_loss(noisy, clean_condition.detach())
        if self.config.variant != "c4":
            return images.new_zeros(())
        with torch.no_grad():
            clean = self.conditioner(self.frequency_features(images))
        rng_devices = []
        if images.is_cuda:
            device_index = images.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            rng_devices = [device_index]
        with torch.random.fork_rng(devices=rng_devices):
            perturbed = (
                images
                + self.config.consistency_noise_std * torch.randn_like(images)
            )
        noisy = self.conditioner(self.frequency_features(perturbed))
        return F.mse_loss(noisy, clean)

    def forward(self, images: Tensor):
        condition = self._external_condition
        if (
            condition is None
            and self.conditioner is not None
            and self.config.variant not in {"c5", "c6", "c7", "c8", "c9", "c10"}
        ):
            condition = self.conditioner(self.frequency_features(images))
        self._set_condition(condition, self._external_risk)
        try:
            return self.visual_encoder(images)
        finally:
            self._set_condition(None, None)


def svfm_regularization(
    module: nn.Module,
    config: SVFMConfig,
) -> Dict[str, Tensor]:
    adapters = list(iter_svfm_adapters(module))
    if not adapters:
        raise RuntimeError("SVFM regularization requested without attached adapters")
    spectral = torch.stack([item.relative_shift_penalty() for item in adapters]).mean()
    conditional = torch.stack([item.conditional_penalty() for item in adapters]).mean()
    total = (
        config.spectral_l2_weight * spectral
        + config.conditional_l2_weight * conditional
    )
    return {"total": total, "spectral": spectral, "conditional": conditional}


def svfm_basis_orthogonality(module: nn.Module) -> Tensor:
    """Average C9 spectral-basis orthogonality penalty."""

    adapters = list(iter_svfm_adapters(module))
    if not adapters:
        raise RuntimeError("SVFM basis regularization requires attached adapters")
    values = [adapter.basis_orthogonality_penalty() for adapter in adapters]
    return torch.stack(values).mean()


@torch.no_grad()
def svfm_shift_statistics(module: nn.Module) -> Dict[str, float]:
    """Report relative Frobenius weight changes across adapted projections.

    Because the SVD bases are orthonormal, ``||delta_s|| / ||s0||`` equals
    ``||delta_W||_F / ||W0||_F``. This remains meaningful when the singular
    spectrum contains values close to zero.
    """
    adapters = list(iter_svfm_adapters(module))
    if not adapters:
        return {"mean_relative_shift": 0.0, "max_relative_shift": 0.0}
    stats = [item.shift_statistics() for item in adapters]
    mean_shift = torch.stack([item[0] for item in stats]).mean().item()
    max_shift = torch.stack([item[1] for item in stats]).max().item()
    return {
        "mean_relative_shift": float(mean_shift),
        "max_relative_shift": float(max_shift),
    }


def svfm_trainable_state_dict(module: nn.Module) -> Dict[str, Tensor]:
    """Return only trainable SVFM tensors for a compact plug-in checkpoint."""

    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    return {
        name: value
        for name, value in module.state_dict().items()
        if name in trainable
    }


def svfm_metadata(config: SVFMConfig, module: nn.Module) -> Dict[str, object]:
    method = (
        "M3-CSST-SVF" if config.csst_enabled else
        "M3-VC-HSVF" if config.vc_hsvf_enabled else
        "M3-Support-Calibrated-Static-SVF" if config.selection_enabled else
        f"M3-SVFM-{config.variant.upper()}"
    )
    return {
        "method": method,
        "config": asdict(config),
        "shift_statistics": svfm_shift_statistics(module),
        "core_trainable_singular_values": sum(
            adapter.core_parameter_count()
            for adapter in iter_svfm_adapters(module)
        ),
    }

"""Fair-protocol trainer for the versioned M3-SVFM plug-in."""

from __future__ import annotations

import os.path as osp

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn import functional as F

from dassl.engine import TRAINER_REGISTRY
from dassl.metrics import compute_accuracy
from dassl.optim import build_lr_scheduler, build_optimizer
from dassl.utils import load_checkpoint
from open_clip.src.open_clip import create_model_from_pretrained

from trainers.BiomedCoOp.biomedcoop_biomedclip import (
    BiomedCoOp_BiomedCLIP,
    CustomCLIP,
    l2_normalize,
)

from .svfm import (
    SVFMConfig,
    SVFMVisualEncoder,
    attach_biomedclip_svfm,
    confusion_pair_objective,
    iter_svfm_adapters,
    safe_dynamic_gate,
    selective_boundary_objective,
    svfm_basis_orthogonality,
    svfm_regularization,
    svfm_shift_statistics,
)
from .spectral_calibration import calibrate_or_load_selection
from .spectral_calibration import named_svfm_adapters


def _config_from_cfg(cfg) -> SVFMConfig:
    node = cfg.TRAINER.SVFM
    return SVFMConfig(
        variant=str(node.VARIANT).lower(),
        image_layer_indices=tuple(int(value) for value in node.IMAGE_LAYER_INDICES),
        text_layer_indices=tuple(int(value) for value in node.TEXT_LAYER_INDICES),
        adapt_qkv=bool(node.ADAPT_QKV),
        adapt_attention_output=bool(node.ADAPT_ATTENTION_OUTPUT),
        adapt_mlp_input=bool(node.ADAPT_MLP_INPUT),
        adapt_mlp_output=bool(node.ADAPT_MLP_OUTPUT),
        frequency_conditioning=bool(node.FREQUENCY_CONDITIONING),
        frequency_hidden_dim=int(node.FREQUENCY_HIDDEN_DIM),
        frequency_groups=int(node.FREQUENCY_GROUPS),
        conditional_layer_indices=tuple(
            int(value) for value in node.CONDITIONAL_LAYER_INDICES
        ),
        descriptor_layer_indices=tuple(
            int(value) for value in node.DESCRIPTOR_LAYER_INDICES
        ),
        conditional_qkv_components=tuple(
            int(value) for value in node.CONDITIONAL_QKV_COMPONENTS
        ),
        conditional_attention_output=bool(node.CONDITIONAL_ATTENTION_OUTPUT),
        conditional_mlp_input=bool(node.CONDITIONAL_MLP_INPUT),
        conditional_mlp_output=bool(node.CONDITIONAL_MLP_OUTPUT),
        conditional_init_scale=float(node.CONDITIONAL_INIT_SCALE),
        conditional_max_relative_scale=float(
            node.CONDITIONAL_MAX_RELATIVE_SCALE
        ),
        spectral_basis_count=int(node.SPECTRAL_BASIS_COUNT),
        basis_orthogonality_weight=float(node.BASIS_ORTHOGONALITY_WEIGHT),
        safe_gate_floor=float(node.SAFE_GATE_FLOOR),
        safe_gate_uncertainty_weight=float(node.SAFE_GATE_UNCERTAINTY_WEIGHT),
        focus_class_indices=tuple(int(value) for value in node.FOCUS_CLASS_INDICES),
        focus_rescue_weight=float(node.FOCUS_RESCUE_WEIGHT),
        nonfocus_protection_weight=float(node.NONFOCUS_PROTECTION_WEIGHT),
        low_frequency_boundary=float(node.LOW_FREQUENCY_BOUNDARY),
        high_frequency_boundary=float(node.HIGH_FREQUENCY_BOUNDARY),
        max_conditional_risk=float(node.MAX_CONDITIONAL_RISK),
        min_conditional_risk=float(node.MIN_CONDITIONAL_RISK),
        confidence_threshold=float(node.CONFIDENCE_THRESHOLD),
        preservation_temperature=float(node.PRESERVATION_TEMPERATURE),
        preservation_weight=float(node.PRESERVATION_WEIGHT),
        consistency_weight=float(node.CONSISTENCY_WEIGHT),
        consistency_noise_std=float(node.CONSISTENCY_NOISE_STD),
        token_topk_fraction=float(node.TOKEN_TOPK_FRACTION),
        hard_residual_weight=float(node.HARD_RESIDUAL_WEIGHT),
        margin_weight=float(node.MARGIN_WEIGHT),
        margin_target=float(node.MARGIN_TARGET),
        risk_supervision_weight=float(node.RISK_SUPERVISION_WEIGHT),
        spectral_l2_weight=float(node.SPECTRAL_L2_WEIGHT),
        conditional_l2_weight=float(node.CONDITIONAL_L2_WEIGHT),
        selection_enabled=bool(node.SELECTION_ENABLED),
        selection_score=str(node.SELECTION_SCORE).lower(),
        budget_ratio=float(node.BUDGET_RATIO),
        budget_scope=str(node.BUDGET_SCOPE).lower(),
        calibration_views=int(node.CALIBRATION_VIEWS),
        selection_seed=int(node.SELECTION_SEED),
        selection_manifest=str(node.SELECTION_MANIFEST),
        vc_hsvf_enabled=bool(node.VC_HSVF.ENABLED),
        vc_hsvf_band_enabled=bool(node.VC_HSVF.BAND_ENABLED),
        vc_hsvf_bands=int(node.VC_HSVF.BANDS),
        vc_hsvf_ratio=float(node.VC_HSVF.RATIO),
        vc_hsvf_views=int(node.VC_HSVF.VIEWS),
        vc_hsvf_seed=int(node.VC_HSVF.SEED),
        vc_hsvf_manifest=str(node.VC_HSVF.MANIFEST),
        csst_enabled=bool(node.CSST.ENABLED),
        csst_method=str(node.CSST.METHOD).lower(),
        csst_rank=int(node.CSST.RANK),
        csst_splits=int(node.CSST.SPLITS),
        csst_views=int(node.CSST.VIEWS),
        csst_seed=int(node.CSST.SEED),
        csst_manifest=str(node.CSST.MANIFEST),
    )


def _load_frozen_baseline_prompt(model: CustomCLIP, checkpoint_path: str) -> None:
    if not checkpoint_path:
        raise ValueError(
            "TRAINER.SVFM.BASELINE_PROMPT_CHECKPOINT is required. "
            "Use the matching seed's completed BiomedCoOp baseline checkpoint."
        )
    if not osp.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"baseline prompt checkpoint does not exist: {checkpoint_path}"
        )
    checkpoint = load_checkpoint(checkpoint_path)
    state_dict = checkpoint.get("state_dict", checkpoint)
    candidates = (
        "prompt_learner.ctx",
        "module.prompt_learner.ctx",
        "ctx",
    )
    source = None
    source_name = None
    for name in candidates:
        if name in state_dict:
            source = state_dict[name]
            source_name = name
            break
    if source is None:
        raise KeyError(
            "baseline checkpoint contains no prompt context; tried "
            + ", ".join(candidates)
        )
    target = model.prompt_learner.ctx
    if tuple(source.shape) != tuple(target.shape):
        raise ValueError(
            "baseline prompt shape mismatch: "
            f"checkpoint={tuple(source.shape)}, model={tuple(target.shape)}"
        )
    with torch.no_grad():
        target.copy_(source.to(device=target.device, dtype=target.dtype))
    print(
        "Loaded and froze baseline prompt from {} (key={}, epoch={})".format(
            checkpoint_path,
            source_name,
            checkpoint.get("epoch", "unknown"),
        )
    )


class _TrainableCheckpoint(nn.Module):
    """Compact state container sharing the model's trainable Parameters."""

    def __init__(self, named_parameters):
        super().__init__()
        encoded = {}
        self.name_map = {}
        for index, (name, parameter) in enumerate(named_parameters):
            key = f"p{index:04d}"
            encoded[key] = parameter
            self.name_map[key] = name
        self.parameters_by_id = nn.ParameterDict(encoded)


class BiomedCoOpSVFM(CustomCLIP):
    """BiomedCoOp plus an independent multimodal spectral expert.

    The default fair protocol learns the prompt and M3 jointly in one run.
    A frozen completed baseline prompt is supported only as a separately
    labelled two-stage diagnostic.
    """

    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__(cfg, classnames, biomedclip_model)
        self.svfm_config = _config_from_cfg(cfg)
        invalid_focus = [
            index
            for index in self.svfm_config.focus_class_indices
            if index >= self.n_cls
        ]
        if invalid_focus:
            raise ValueError(
                f"C10 focus class indices {invalid_focus} exceed {self.n_cls} classes"
            )
        self.prompt_mode = str(cfg.TRAINER.SVFM.PROMPT_MODE).lower()

        # Adapter construction contains small randomly initialized frequency
        # networks. Forking RNG prevents those allocations from changing the
        # support sampler and augmentation trajectory of the fair protocol.
        with torch.random.fork_rng(devices=[]):
            attachment = attach_biomedclip_svfm(
                self.text_encoder.model,
                self.svfm_config,
            )
            self.image_encoder = SVFMVisualEncoder(
                self.image_encoder,
                self.svfm_config,
                class_count=self.n_cls,
                pair_dim=(
                    int(self.text_encoder.model.text.output_dim)
                    if self.svfm_config.variant == "c9"
                    else None
                ),
            )
        self.svfm_attachment = attachment

    def _static_teacher_and_risk(self, image):
        rng_devices = []
        if image.is_cuda:
            device_index = image.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            rng_devices = [device_index]
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
            prompts = self.prompt_learner()
            text_features = l2_normalize(
                self.text_encoder(prompts, self.tokenized_prompts)
            )
            token_features = None
            if self.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
                raw_image_features, token_features = (
                    self.image_encoder.capture_static_tokens(
                        image.type(self.dtype)
                    )
                )
            else:
                raw_image_features = self.image_encoder.forward_static(
                    image.type(self.dtype)
                )
            image_features = l2_normalize(raw_image_features)
            logits = self.logit_scale.exp() * image_features @ text_features.t()
            probabilities = logits.float().softmax(dim=1)
            confidence = probabilities.amax(dim=1)
            if self.n_cls > 1:
                entropy = -(
                    probabilities * probabilities.clamp_min(1.0e-8).log()
                ).sum(dim=1) / torch.log(
                    probabilities.new_tensor(float(self.n_cls))
                )
                chance = 1.0 / float(self.n_cls)
                uncertainty = (1.0 - confidence) / (1.0 - chance)
            else:
                entropy = torch.zeros_like(confidence)
                uncertainty = torch.zeros_like(confidence)
            uncertainty = uncertainty.clamp(0.0, 1.0)
            if self.svfm_config.variant == "c4":
                risk = self.svfm_config.max_conditional_risk * (
                    0.5 * uncertainty + 0.5 * entropy.clamp(0.0, 1.0)
                )
            else:
                risk = None
            preservation_mask = confidence >= self.svfm_config.confidence_threshold
            pair_features = None
            if self.svfm_config.variant == "c9":
                if self.n_cls < 2:
                    pair_features = torch.zeros_like(text_features[:1]).expand(
                        image.shape[0], -1
                    )
                else:
                    pair_indices = logits.topk(2, dim=1).indices
                    pair_features = l2_normalize(
                        text_features.index_select(0, pair_indices[:, 1])
                        - text_features.index_select(0, pair_indices[:, 0])
                    ).detach()
        if risk is not None:
            risk = risk.detach()
        return (
            logits.detach(),
            risk,
            preservation_mask,
            token_features,
            pair_features,
        )

    def _dynamic_auxiliary(
        self,
        image,
        label,
        logits,
        static_logits,
        preservation_mask,
        token_features=None,
        condition=None,
        risk_fraction=None,
        class_probabilities=None,
        pair_features=None,
    ):
        auxiliary = svfm_regularization(self, self.svfm_config)
        temperature = self.svfm_config.preservation_temperature
        per_sample = F.kl_div(
            F.log_softmax(logits.float() / temperature, dim=1),
            F.softmax(static_logits.float() / temperature, dim=1),
            reduction="none",
        ).sum(dim=1) * (temperature * temperature)
        protected = preservation_mask
        if self.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
            protected = protected & (static_logits.argmax(dim=1) == label)
        if protected.any():
            preservation = per_sample[protected].mean()
        else:
            preservation = per_sample.sum() * 0.0
        consistency = self.image_encoder.condition_consistency_loss(
            image,
            token_features=token_features,
            clean_condition=condition,
            class_probabilities=class_probabilities,
            pair_features=pair_features,
        )
        auxiliary["preservation"] = preservation
        auxiliary["consistency"] = consistency
        hard_residual = logits.new_zeros(())
        margin = logits.new_zeros(())
        risk_supervision = logits.new_zeros(())
        harm_protection = logits.new_zeros(())
        if self.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
            teacher_probabilities = static_logits.float().softmax(dim=1)
            true_probability = teacher_probabilities.gather(
                1, label.reshape(-1, 1)
            ).squeeze(1)
            hard_weight = (1.0 - true_probability).detach().clamp_min(0.05)
            normalizer = hard_weight.sum().clamp_min(1.0e-6)
            per_sample_ce = F.cross_entropy(logits, label, reduction="none")
            hard_residual = (hard_weight * per_sample_ce).sum() / normalizer

            class_mask = F.one_hot(label, num_classes=self.n_cls).bool()
            student_other = logits.float().masked_fill(
                class_mask, torch.finfo(torch.float32).min
            ).amax(dim=1)
            teacher_other = static_logits.float().masked_fill(
                class_mask, torch.finfo(torch.float32).min
            ).amax(dim=1)
            student_margin = logits.float().gather(
                1, label.reshape(-1, 1)
            ).squeeze(1) - student_other
            teacher_margin = static_logits.float().gather(
                1, label.reshape(-1, 1)
            ).squeeze(1) - teacher_other
            margin = (
                hard_weight
                * F.relu(
                    teacher_margin.detach()
                    + self.svfm_config.margin_target
                    - student_margin
                )
            ).sum() / normalizer
            risk_target = (1.0 - true_probability).detach().clamp(0.0, 1.0)
            risk_supervision = F.binary_cross_entropy(
                risk_fraction.clamp(1.0e-5, 1.0 - 1.0e-5),
                risk_target,
            )
            if self.svfm_config.variant == "c7":
                # C6's student-side maximum can switch competitors between
                # steps and produced negative late-epoch margin gain.  C7
                # anchors the rescue direction to the static confusion pair
                # and separately prevents regression on static-correct cases.
                margin, harm_protection = confusion_pair_objective(
                    logits,
                    static_logits,
                    label,
                    gain_target=self.svfm_config.margin_target,
                    temperature=0.10,
                )
            elif self.svfm_config.variant == "c8":
                (
                    margin,
                    harm_protection,
                    auxiliary["rescue_fraction"],
                    auxiliary["selective_protected_fraction"],
                ) = selective_boundary_objective(
                    logits,
                    static_logits,
                    label,
                    target_margin=self.svfm_config.margin_target,
                    confidence_threshold=self.svfm_config.confidence_threshold,
                    temperature=0.10,
                )
            elif self.svfm_config.variant == "c9":
                hard_residual = logits.new_zeros(())
                risk_supervision = logits.new_zeros(())
                (
                    margin,
                    harm_protection,
                    auxiliary["rescue_fraction"],
                    auxiliary["selective_protected_fraction"],
                ) = selective_boundary_objective(
                    logits,
                    static_logits,
                    label,
                    target_margin=self.svfm_config.margin_target,
                    confidence_threshold=self.svfm_config.confidence_threshold,
                    temperature=0.10,
                )
            elif self.svfm_config.variant == "c10":
                hard_residual = logits.new_zeros(())
                static_prediction = static_logits.argmax(dim=1)
                risk_target = (static_prediction != label).float().detach()
                risk_supervision = F.binary_cross_entropy(
                    risk_fraction.clamp(1.0e-5, 1.0 - 1.0e-5),
                    risk_target,
                )
                focus = torch.zeros_like(label, dtype=torch.bool)
                for class_index in self.svfm_config.focus_class_indices:
                    focus |= label == int(class_index)
                rescue_weights = torch.ones_like(label, dtype=logits.dtype)
                protection_weights = torch.ones_like(label, dtype=logits.dtype)
                if self.svfm_config.focus_class_indices:
                    rescue_weights = torch.where(
                        focus,
                        rescue_weights * self.svfm_config.focus_rescue_weight,
                        rescue_weights,
                    )
                    protection_weights = torch.where(
                        ~focus,
                        protection_weights
                        * self.svfm_config.nonfocus_protection_weight,
                        protection_weights,
                    )
                (
                    margin,
                    harm_protection,
                    auxiliary["rescue_fraction"],
                    auxiliary["selective_protected_fraction"],
                ) = selective_boundary_objective(
                    logits,
                    static_logits,
                    label,
                    target_margin=self.svfm_config.margin_target,
                    confidence_threshold=self.svfm_config.confidence_threshold,
                    temperature=0.10,
                    rescue_weights=rescue_weights,
                    protection_weights=protection_weights,
                )
        auxiliary["hard_residual"] = hard_residual
        auxiliary["margin"] = margin
        auxiliary["risk_supervision"] = risk_supervision
        auxiliary["harm_protection"] = harm_protection
        with torch.no_grad():
            auxiliary["logit_delta"] = (
                logits.float() - static_logits.float()
            ).abs().mean()
            auxiliary["prediction_change"] = (
                logits.argmax(dim=1) != static_logits.argmax(dim=1)
            ).float().mean()
            class_mask = F.one_hot(label, num_classes=self.n_cls).bool()
            dynamic_margin = logits.float().gather(
                1, label.reshape(-1, 1)
            ).squeeze(1) - logits.float().masked_fill(
                class_mask, torch.finfo(torch.float32).min
            ).amax(dim=1)
            static_margin = static_logits.float().gather(
                1, label.reshape(-1, 1)
            ).squeeze(1) - static_logits.float().masked_fill(
                class_mask, torch.finfo(torch.float32).min
            ).amax(dim=1)
            auxiliary["margin_gain"] = (dynamic_margin - static_margin).mean()
        basis_orthogonality = logits.new_zeros(())
        if self.svfm_config.variant == "c9":
            basis_orthogonality = svfm_basis_orthogonality(self)
        auxiliary["basis_orthogonality"] = basis_orthogonality
        dynamic_total = (
            self.svfm_config.preservation_weight * preservation
            + self.svfm_config.consistency_weight * consistency
            + self.svfm_config.hard_residual_weight * hard_residual
            + self.svfm_config.margin_weight * margin
            + self.svfm_config.risk_supervision_weight * risk_supervision
            + self.svfm_config.basis_orthogonality_weight * basis_orthogonality
        )
        if self.svfm_config.variant in {"c7", "c8", "c9", "c10"}:
            dynamic_total = dynamic_total + (
                self.svfm_config.preservation_weight * harm_protection
            )
        auxiliary["dynamic_total"] = dynamic_total
        if self.svfm_config.variant not in {"c5", "c6", "c7", "c8", "c9", "c10"}:
            auxiliary["total"] = auxiliary["total"] + dynamic_total
        return auxiliary

    def forward(self, image, label=None):
        if self.prompt_mode == "joint":
            static_logits = None
            risk = None
            preservation_mask = None
            token_features = None
            condition = None
            clean_condition = None
            risk_fraction = None
            pair_features = None
            dynamic_gate = None
            if self.svfm_config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}:
                (
                    static_logits,
                    risk,
                    preservation_mask,
                    token_features,
                    pair_features,
                ) = (
                    self._static_teacher_and_risk(image)
                )
                if self.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
                    class_probabilities = static_logits.float().softmax(dim=1)
                    condition, risk_fraction = (
                        self.image_encoder.condition_from_tokens(
                            token_features,
                            class_probabilities=(
                                class_probabilities
                                if self.svfm_config.variant in {"c6", "c7", "c8", "c9", "c10"}
                                else None
                            ),
                            pair_features=(
                                pair_features
                                if self.svfm_config.variant == "c9"
                                else None
                            ),
                        )
                    )
                    clean_condition = condition
                    if self.svfm_config.variant == "c10":
                        dynamic_gate = safe_dynamic_gate(
                            class_probabilities,
                            risk_fraction,
                            confidence_threshold=self.svfm_config.confidence_threshold,
                            floor=self.svfm_config.safe_gate_floor,
                            uncertainty_weight=(
                                self.svfm_config.safe_gate_uncertainty_weight
                            ),
                        )
                        condition = condition * dynamic_gate.unsqueeze(1).to(
                            device=condition.device, dtype=condition.dtype
                        )
                        risk = None
                    else:
                        risk = (
                            self.svfm_config.min_conditional_risk
                            + (
                                self.svfm_config.max_conditional_risk
                                - self.svfm_config.min_conditional_risk
                            )
                            * risk_fraction
                        )
                    self.image_encoder.set_external_condition(condition)
                self.image_encoder.set_external_risk(risk)
            try:
                output = super().forward(image, label, update_scas=False)
            finally:
                self.image_encoder.set_external_risk(None)
                self.image_encoder.set_external_condition(None)
            if not self.prompt_learner.training:
                return output
            if len(output) != 4:
                raise RuntimeError("unexpected BiomedCoOp output in M3-SVFM trainer")
            logits, classification, semantic, distillation = output
            if self.svfm_config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}:
                auxiliary = self._dynamic_auxiliary(
                    image,
                    label,
                    logits,
                    static_logits,
                    preservation_mask,
                    token_features=token_features,
                    condition=(clean_condition if clean_condition is not None else condition),
                    risk_fraction=risk_fraction,
                    class_probabilities=(
                        class_probabilities
                        if self.svfm_config.variant in {"c6", "c7", "c8", "c9", "c10"}
                        else None
                    ),
                    pair_features=(
                        pair_features if self.svfm_config.variant == "c9" else None
                    ),
                )
                auxiliary["risk_mean"] = (
                    risk_fraction.mean()
                    if risk_fraction is not None
                    else risk.mean()
                )
                auxiliary["safe_gate_mean"] = (
                    dynamic_gate.mean()
                    if dynamic_gate is not None
                    else logits.new_ones(())
                )
                auxiliary["preserved_fraction"] = (
                    preservation_mask.float().mean()
                )
            else:
                auxiliary = svfm_regularization(self, self.svfm_config)
            return (
                logits,
                classification,
                semantic,
                distillation,
                auxiliary,
            )

        prompts = self.prompt_learner()
        text_features = l2_normalize(
            self.text_encoder(prompts, self.tokenized_prompts)
        )
        image_features = l2_normalize(
            self.image_encoder(image.type(self.dtype))
        )
        logits = self.logit_scale.exp() * image_features @ text_features.t()
        # Evaluation callers do not provide labels. Checking both conditions
        # makes inference robust even when an external runner toggles only a
        # registered lightweight checkpoint container.
        if label is None:
            return logits
        classification = F.cross_entropy(logits, label)
        auxiliary = svfm_regularization(self, self.svfm_config)
        return logits, classification, auxiliary

    def train(self, mode: bool = True):
        super().train(mode)
        if self.prompt_mode == "frozen_baseline":
            # The prompt and the BiomedCoOp teacher are frozen in the optional
            # two-stage diagnostic protocol only.
            self.prompt_learner.eval()
            self.prompt_learner.ZS_image_encoder.eval()
        return self


@TRAINER_REGISTRY.register()
class BiomedCoOp_SVFM_BiomedCLIP(BiomedCoOp_BiomedCLIP):
    """Multimodal static SVF plus versioned conditional residuals."""

    def check_cfg(self, cfg):
        super().check_cfg(cfg)
        if bool(cfg.TRAINER.SCAS.ENABLED):
            raise ValueError("TRAINER.SCAS.ENABLED must be False for M3-SVFM")
        config = _config_from_cfg(cfg)
        config.validate()
        node = cfg.TRAINER.SVFM
        if any(x.ENABLED for x in (node.SDP, node.RASM, node.CSST, node.VC_HSVF)):
            raise ValueError('Optional spectral pilots are not part of CMSR')
        if config.variant != 'c3' or config.frequency_conditioning or config.selection_enabled:
            raise ValueError('CMSR requires unconditioned static C3')
        prompt_mode = str(node.PROMPT_MODE).lower()
        if prompt_mode not in {"joint", "frozen_baseline"}:
            raise ValueError(
                "TRAINER.SVFM.PROMPT_MODE must be joint or frozen_baseline"
            )
        if (
            config.variant in {"c4", "c5", "c6", "c7", "c8", "c9", "c10"}
            and prompt_mode != "joint"
        ):
            raise ValueError("M3-SVFM C4-C10 requires PROMPT_MODE joint")
        if (
            config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}
            and cfg.TRAINER.BIOMEDCOOP.PREC != "fp32"
        ):
            raise ValueError(
                "M3-SVFM C5-C10 currently requires BIOMEDCOOP.PREC fp32"
            )
        if (
            prompt_mode == "frozen_baseline"
            and not str(cfg.TRAINER.SVFM.BASELINE_PROMPT_CHECKPOINT)
        ):
            raise ValueError(
                "frozen_baseline mode requires "
                "TRAINER.SVFM.BASELINE_PROMPT_CHECKPOINT"
            )
        if float(cfg.TRAINER.SVFM.LR) <= 0.0:
            raise ValueError("TRAINER.SVFM.LR must be positive")
        if float(cfg.TRAINER.SVFM.WEIGHT_DECAY) < 0.0:
            raise ValueError("TRAINER.SVFM.WEIGHT_DECAY must be non-negative")

    def build_model(self):
        cfg = self.cfg
        node = cfg.TRAINER.SVFM
        classnames = self.dm.dataset.classnames

        print(f"Loading BiomedCLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, _ = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        if cfg.TRAINER.BIOMEDCOOP.PREC in ("fp32", "amp"):
            biomedclip_model.float()

        print(f"Building M3-SVFM {str(node.VARIANT).upper()}")
        self.model = BiomedCoOpSVFM(cfg, classnames, biomedclip_model.eval())
        prompt_mode = str(node.PROMPT_MODE).lower()
        if prompt_mode == "frozen_baseline":
            _load_frozen_baseline_prompt(
                self.model,
                str(node.BASELINE_PROMPT_CHECKPOINT),
            )

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for adapter in iter_svfm_adapters(self.model):
            for parameter in adapter.parameters():
                parameter.requires_grad_(True)
        if self.model.image_encoder.conditioner is not None:
            for parameter in self.model.image_encoder.conditioner.parameters():
                parameter.requires_grad_(True)
        if prompt_mode == "joint":
            self.model.prompt_learner.ctx.requires_grad_(True)

        self.model.to(self.device)
        self.spectral_selection_manifest = None
        if self.model.svfm_config.selection_enabled:
            manifest_path = str(node.SELECTION_MANIFEST).strip()
            if not manifest_path:
                manifest_path = osp.join(cfg.OUTPUT_DIR, "spectral_selection.json")

            def _calibration_forward(batch):
                image, label = self.parse_batch_train(batch)
                return self.model(image), label

            manifest, reused = calibrate_or_load_selection(
                self.model,
                self.train_loader_x,
                _calibration_forward,
                score_method=self.model.svfm_config.selection_score,
                budget_ratio=self.model.svfm_config.budget_ratio,
                budget_scope=self.model.svfm_config.budget_scope,
                calibration_views=self.model.svfm_config.calibration_views,
                selection_seed=self.model.svfm_config.selection_seed,
                manifest_path=manifest_path,
            )
            self.spectral_selection_manifest = manifest
            action = "Loaded" if reused else "Calibrated and saved"
            print(
                "{} Support-Calibrated Static-SVF mask: {} / {} values ({:.2%}) at {}".format(
                    action,
                    manifest["selected_singular_values"],
                    manifest["total_singular_values"],
                    (
                        float(manifest["selected_singular_values"])
                        / max(1.0, float(manifest["total_singular_values"]))
                    ),
                    manifest_path,
                )
            )
        self.sdp_regularizer = None
        self.dynamic_parameters = []
        if self.model.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
            seen = set()
            for adapter in iter_svfm_adapters(self.model):
                if not adapter.conditional:
                    continue
                for name, parameter in adapter.named_parameters():
                    if name in {"singular_values", "selected_singular_values"} or id(parameter) in seen:
                        continue
                    seen.add(id(parameter))
                    self.dynamic_parameters.append(parameter)
            for parameter in self.model.image_encoder.conditioner.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    self.dynamic_parameters.append(parameter)
        trainable = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and parameter.numel() > 0
        ]
        prompt_trainable = [
            item for item in trainable if item[0] == "prompt_learner.ctx"
        ]
        svfm_trainable = [
            item for item in trainable if item[0] != "prompt_learner.ctx"
        ]
        self.svfm_checkpoint = _TrainableCheckpoint(svfm_trainable)
        core_count = sum(
            adapter.core_parameter_count()
            for adapter in iter_svfm_adapters(self.model)
        )
        total_count = sum(parameter.numel() for _, parameter in trainable)
        print(f"M3-SVFM attachment: {self.model.svfm_attachment}")
        print(f"M3-SVFM core singular values: {core_count}")
        print(f"M3-SVFM total trainable parameters: {total_count}")
        trainable_tensor_count = len(trainable)
        print(
            "M3-SVFM trainable tensors: {} (spectral={}, other={})".format(
                trainable_tensor_count,
                sum(
                    name.endswith("singular_values")
                    or name.endswith("selected_singular_values")
                    or name.endswith("csst_coefficients")
                    for name, _ in trainable
                ),
                sum(
                    not (
                        name.endswith("singular_values")
                        or name.endswith("selected_singular_values")
                        or name.endswith("csst_coefficients")
                    )
                    for name, _ in trainable
                ),
            )
        )

        if svfm_trainable:
            self.svfm_optim = torch.optim.AdamW(
                self.svfm_checkpoint.parameters(),
                lr=float(node.LR),
                weight_decay=float(node.WEIGHT_DECAY),
                betas=(float(node.ADAM_BETA1), float(node.ADAM_BETA2)),
            )
            self.svfm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.svfm_optim,
                T_max=int(cfg.OPTIM.MAX_EPOCH),
                eta_min=float(node.ETA_MIN),
            )
            self.register_model(
                "svfm",
                self.svfm_checkpoint,
                self.svfm_optim,
                self.svfm_sched,
            )
        else:
            self.svfm_optim = None
            self.svfm_sched = None
            print("Support-Calibrated Static-SVF budget is zero; no SVF optimizer created")
        if prompt_mode == "joint":
            self.prompt_checkpoint = _TrainableCheckpoint(prompt_trainable)
            self.prompt_optim = build_optimizer(
                self.prompt_checkpoint,
                cfg.OPTIM,
            )
            self.prompt_sched = build_lr_scheduler(
                self.prompt_optim,
                cfg.OPTIM,
            )
            self.register_model(
                "prompt_learner",
                self.prompt_checkpoint,
                self.prompt_optim,
                self.prompt_sched,
            )
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.scaler = (
            GradScaler() if cfg.TRAINER.BIOMEDCOOP.PREC == "amp" else None
        )
        print(
            "M3-SVFM optimizer: AdamW(lr={}, weight_decay={}, betas=({}, {}))".format(
                float(node.LR),
                float(node.WEIGHT_DECAY),
                float(node.ADAM_BETA1),
                float(node.ADAM_BETA2),
            )
        )
        if prompt_mode == "joint":
            print(
                "BiomedCoOp prompt optimizer: {}(lr={}, weight_decay={})".format(
                    str(cfg.OPTIM.NAME),
                    float(cfg.OPTIM.LR),
                    float(cfg.OPTIM.WEIGHT_DECAY),
                )
            )

    def set_model_mode(self, mode="train", names=None):
        """Synchronize the owned BiomedCLIP with the compact checkpoint model."""

        super().set_model_mode(mode, names)
        self.model.train(mode == "train")

    def _backward_with_projection_kdsp_routing(self, loss, distillation):
        """Remove only KDSP's gradient contribution from the visual projection.

        The coordination arm keeps the complete loss for all other trainable
        parameters.  A small parameter hook subtracts the KDSP-only gradient
        from the projection after that gradient has been measured on the same
        forward graph.  This preserves the original optimizer, scheduler and
        checkpoint protocol while making the routing rule explicit.
        """
        if self.cfg.TRAINER.BIOMEDCOOP.PREC != "fp32":
            raise RuntimeError("projection KDSP routing requires fp32 precision")
        projection = self.model.image_encoder.visual_encoder.head.proj
        parameters = list(projection.parameters())
        kdsp_gradients = torch.autograd.grad(
            distillation,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        handles = []
        for parameter, kdsp_gradient in zip(parameters, kdsp_gradients):
            if kdsp_gradient is None:
                continue
            detached = kdsp_gradient.detach()
            handles.append(
                parameter.register_hook(
                    lambda gradient, detached=detached: gradient - detached
                )
            )
        try:
            self.model_backward_and_update(loss)
        finally:
            for handle in handles:
                handle.remove()

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        sdp_penalty = (self.sdp_regularizer() if self.sdp_regularizer is not None
                       else self.model.prompt_learner.ctx.new_zeros(()))
        sdp_proximal = self.sdp_regularizer is not None and self.cfg.TRAINER.SVFM.SDP.PROXIMAL
        sdp_backward = sdp_penalty.new_zeros(()) if sdp_proximal else sdp_penalty
        precision = self.cfg.TRAINER.BIOMEDCOOP.PREC
        if precision == "amp":
            with autocast():
                output = self.model(image, label)
                if self.model.prompt_mode == "joint":
                    logits, classification, semantic, distillation, auxiliary = output
                    loss = (
                        classification
                        + semantic
                        + distillation
                        + auxiliary["total"]
                    )
                else:
                    logits, classification, auxiliary = output
                    semantic = classification.new_zeros(())
                    distillation = classification.new_zeros(())
                    loss = classification + auxiliary["total"]
            loss = loss + sdp_backward
            for optimizer in self._optims.values():
                optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            for optimizer in self._optims.values():
                self.scaler.step(optimizer)
            self.scaler.update()
        else:
            output = self.model(image, label)
            if self.model.prompt_mode == "joint":
                logits, classification, semantic, distillation, auxiliary = output
                main_loss = (
                    classification
                    + semantic
                    + distillation
                    + auxiliary["total"]
                )
            else:
                logits, classification, auxiliary = output
                semantic = classification.new_zeros(())
                distillation = classification.new_zeros(())
                main_loss = classification + auxiliary["total"]
            main_loss = main_loss + sdp_backward
            if self.model.svfm_config.variant in {"c5", "c6", "c7", "c8", "c9", "c10"}:
                if getattr(self.model, "projection_kdsp_detached", False):
                    raise RuntimeError(
                        "projection KDSP routing is defined only for static C3"
                    )
                dynamic_loss = auxiliary["dynamic_total"]
                for optimizer in self._optims.values():
                    optimizer.zero_grad()
                main_loss.backward(retain_graph=True)
                dynamic_grads = torch.autograd.grad(
                    dynamic_loss,
                    self.dynamic_parameters,
                    allow_unused=True,
                )
                for parameter, gradient in zip(
                    self.dynamic_parameters, dynamic_grads
                ):
                    if gradient is None:
                        continue
                    if parameter.grad is None:
                        parameter.grad = gradient
                    else:
                        parameter.grad.add_(gradient)
                for optimizer in self._optims.values():
                    optimizer.step()
                loss = main_loss.detach() + dynamic_loss.detach()
            else:
                loss = main_loss
                if getattr(self.model, "projection_kdsp_detached", False):
                    self._backward_with_projection_kdsp_routing(
                        loss, distillation
                    )
                else:
                    self.model_backward_and_update(loss)

        if sdp_proximal:
            self.sdp_regularizer.proximal_step([self.svfm_optim, self.prompt_optim])
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        shifts = svfm_shift_statistics(self.model)
        return {
            "loss": loss.item() + (sdp_penalty.item() if sdp_proximal else 0.0),
            "loss_ce": classification.item(),
            "loss_sccm": semantic.item(),
            "loss_kdsp": distillation.item(),
            "loss_sdp": sdp_penalty.item(),
            "loss_sv": auxiliary["spectral"].item(),
            "loss_cond": auxiliary["conditional"].item(),
            "loss_preserve": auxiliary.get(
                "preservation", classification.new_zeros(())
            ).item(),
            "loss_consistency": auxiliary.get(
                "consistency", classification.new_zeros(())
            ).item(),
            "loss_hard": auxiliary.get(
                "hard_residual", classification.new_zeros(())
            ).item(),
            "loss_margin": auxiliary.get(
                "margin", classification.new_zeros(())
            ).item(),
            "loss_risk": auxiliary.get(
                "risk_supervision", classification.new_zeros(())
            ).item(),
            "loss_harm": auxiliary.get(
                "harm_protection", classification.new_zeros(())
            ).item(),
            "loss_basis": auxiliary.get(
                "basis_orthogonality", classification.new_zeros(())
            ).item(),
            "rescue_fraction": auxiliary.get(
                "rescue_fraction", classification.new_zeros(())
            ).item(),
            "selective_protected_fraction": auxiliary.get(
                "selective_protected_fraction", classification.new_zeros(())
            ).item(),
            "risk_mean": auxiliary.get(
                "risk_mean", classification.new_zeros(())
            ).item(),
            "safe_gate_mean": auxiliary.get(
                "safe_gate_mean", classification.new_zeros(())
            ).item(),
            "preserved_fraction": auxiliary.get(
                "preserved_fraction", classification.new_zeros(())
            ).item(),
            "dynamic_logit_delta": auxiliary.get(
                "logit_delta", classification.new_zeros(())
            ).item(),
            "dynamic_margin_gain": auxiliary.get(
                "margin_gain", classification.new_zeros(())
            ).item(),
            "dynamic_change_rate": auxiliary.get(
                "prediction_change", classification.new_zeros(())
            ).item(),
            "sv_shift": shifts["mean_relative_shift"],
            "sv_max": shifts["max_relative_shift"],
            "acc": compute_accuracy(logits, label)[0].item(),
        }

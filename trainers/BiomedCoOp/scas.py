"""Support-conditioned clinical attribute selection for BiomedCoOp.

SCAS turns BiomedCoOp's frozen LLM prompt bank into a class-specific semantic
teacher.  During a short warm-up period it accumulates, for each support
sample, the difference between the matching-class prompt score and the
strongest counter-class score.  The accumulated evidence is converted into a
shot-aware, shrinkage-regularized prompt distribution.

Versions 1 and 2 contain no trainable parameters. Version 3 additionally uses
a class-isolated low-rank context residual. The residual is implemented below
as a separate module so its gradients can never leak into BiomedCoOp's shared
context branch.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


class ClassSpecificLowRankContextResidual(nn.Module):
    """Zero-initialized, class-isolated low-rank prompt residual.

    Every class owns both factors, rather than sharing a basis across classes.
    This is important for SCAS-v3: a semantic update for one class must not
    mutate the prompt parameters used by another class. The right factors are
    initialized with orthonormal rows while the left factors start at zero, so
    enabling the module initially reproduces the base prompt exactly while
    still providing a useful first-step gradient for the left factors.
    """

    def __init__(
        self,
        num_classes: int,
        num_context_tokens: int,
        context_dim: int,
        rank: int = 4,
        scale: float = 0.1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("SCAS residual requires at least two classes")
        if num_context_tokens < 1 or context_dim < 1:
            raise ValueError("SCAS residual dimensions must be positive")
        if rank < 1 or rank > min(num_context_tokens, context_dim):
            raise ValueError(
                "SCAS residual rank must be in [1, min(n_ctx, context_dim)]"
            )
        if scale <= 0:
            raise ValueError("SCAS residual scale must be positive")

        self.num_classes = int(num_classes)
        self.num_context_tokens = int(num_context_tokens)
        self.context_dim = int(context_dim)
        self.rank = int(rank)
        self.scale = float(scale)

        left = torch.zeros(
            self.num_classes,
            self.num_context_tokens,
            self.rank,
            dtype=dtype,
        )
        right = torch.empty(
            self.num_classes,
            self.rank,
            self.context_dim,
            dtype=torch.float32,
        )
        # A private generator makes the residual basis reproducible without
        # consuming the experiment's global RNG stream. This preserves the
        # exact sampler/augmentation trajectory of the BiomedCoOp baseline.
        basis_generator = torch.Generator(device="cpu")
        basis_generator.manual_seed(314159)
        for class_index in range(self.num_classes):
            nn.init.orthogonal_(
                right[class_index], generator=basis_generator
            )

        self.left = nn.Parameter(left)
        self.right = nn.Parameter(right.to(dtype=dtype))

    def forward(self) -> torch.Tensor:
        residual = torch.einsum("cnr,crd->cnd", self.left, self.right)
        return residual * self.scale

    def penalty(self) -> torch.Tensor:
        """Mean squared residual used as a lightweight trust-region penalty."""

        return self.forward().float().pow(2).mean()


class SupportConditionedAttributeSelector(nn.Module):
    """Estimate class-specific prompt weights from a labelled support set."""

    def __init__(self, cfg, num_classes: int, num_prompts: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("SCAS requires at least two classes")
        if num_prompts < 1:
            raise ValueError("SCAS requires at least one prompt per class")

        self.num_classes = int(num_classes)
        self.num_prompts = int(num_prompts)
        self.version = str(getattr(cfg, "VERSION", "v1")).lower()
        self.temperature = float(cfg.TEMPERATURE)
        self.topk = int(cfg.TOPK)
        self.prior_count = float(cfg.PRIOR_COUNT)
        self.negative_weight = float(cfg.NEGATIVE_WEIGHT)
        self.utility_temperature = float(
            getattr(cfg, "UTILITY_TEMPERATURE", 0.05)
        )
        self.utility_lcb_z = float(getattr(cfg, "UTILITY_LCB_Z", 1.0))
        self.min_utility = float(getattr(cfg, "MIN_UTILITY", 0.0))
        self.max_gate = float(getattr(cfg, "MAX_GATE", 0.8))
        self.utility_balanced_accuracy_weight = float(
            getattr(cfg, "UTILITY_BALANCED_ACCURACY_WEIGHT", 0.5)
        )
        self.utility_harm_weight = float(
            getattr(cfg, "UTILITY_HARM_WEIGHT", 2.0)
        )
        self.validation_veto = bool(getattr(cfg, "VALIDATION_VETO", True))
        self.min_validation_utility = float(
            getattr(cfg, "MIN_VALIDATION_UTILITY", 0.0)
        )
        self.min_support_count = int(
            getattr(cfg, "MIN_SUPPORT_COUNT", 2)
        )

        if self.version not in {"v1", "v2", "v3"}:
            raise ValueError("TRAINER.SCAS.VERSION must be 'v1', 'v2', or 'v3'")
        if self.temperature <= 0:
            raise ValueError("TRAINER.SCAS.TEMPERATURE must be positive")
        if self.topk < 0:
            raise ValueError("TRAINER.SCAS.TOPK cannot be negative")
        if self.prior_count < 0:
            raise ValueError("TRAINER.SCAS.PRIOR_COUNT cannot be negative")
        if self.negative_weight < 0:
            raise ValueError("TRAINER.SCAS.NEGATIVE_WEIGHT cannot be negative")
        if self.utility_temperature <= 0:
            raise ValueError(
                "TRAINER.SCAS.UTILITY_TEMPERATURE must be positive"
            )
        if self.utility_lcb_z < 0:
            raise ValueError("TRAINER.SCAS.UTILITY_LCB_Z cannot be negative")
        if not 0.0 <= self.max_gate <= 1.0:
            raise ValueError("TRAINER.SCAS.MAX_GATE must be in [0, 1]")
        if self.utility_balanced_accuracy_weight < 0:
            raise ValueError(
                "TRAINER.SCAS.UTILITY_BALANCED_ACCURACY_WEIGHT cannot be negative"
            )
        if self.utility_harm_weight < 0:
            raise ValueError("TRAINER.SCAS.UTILITY_HARM_WEIGHT cannot be negative")
        if self.min_support_count < 1:
            raise ValueError(
                "TRAINER.SCAS.MIN_SUPPORT_COUNT must be at least one"
            )

        self.register_buffer(
            "evidence_sum",
            torch.zeros(self.num_classes, self.num_prompts, dtype=torch.float32),
        )
        self.register_buffer(
            "class_count",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer("update_count", torch.zeros((), dtype=torch.long))
        self.register_buffer(
            "utility_mean", torch.zeros(self.num_classes, dtype=torch.float32)
        )
        self.register_buffer(
            "utility_lcb", torch.zeros(self.num_classes, dtype=torch.float32)
        )
        self.register_buffer(
            "class_gate", torch.zeros(self.num_classes, dtype=torch.float32)
        )
        self.register_buffer(
            "utility_macro_f1_gain",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer(
            "utility_balanced_accuracy_gain",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer(
            "utility_other_class_harm",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer(
            "utility_jackknife_se",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer(
            "validation_utility_lcb",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer(
            "validation_other_class_harm",
            torch.zeros(self.num_classes, dtype=torch.float32),
        )
        self.register_buffer("finalized", torch.zeros((), dtype=torch.long))

        # The temporary support bank is needed only to calculate out-of-fold
        # utility at the end of warm-up. Final utility/gate buffers are saved
        # in checkpoints; raw support features are intentionally not saved.
        self._support_features: List[torch.Tensor] = []
        self._support_labels: List[torch.Tensor] = []

    @torch.no_grad()
    def update(
        self,
        image_features: torch.Tensor,
        labels: torch.Tensor,
        prompt_features: torch.Tensor,
    ) -> None:
        """Accumulate positive-minus-hard-negative evidence from one batch.

        Args:
            image_features: Frozen visual features with shape ``[B, D]``.
            labels: Integer class labels with shape ``[B]``.
            prompt_features: Frozen prompt bank with shape ``[C, P, D]``.
        """

        if image_features.ndim != 2:
            raise ValueError("image_features must have shape [B, D]")
        if labels.ndim != 1 or labels.shape[0] != image_features.shape[0]:
            raise ValueError("labels must have shape [B]")
        expected = (self.num_classes, self.num_prompts)
        if prompt_features.ndim != 3 or prompt_features.shape[:2] != expected:
            raise ValueError(
                "prompt_features must have shape [C, P, D], got {}".format(
                    tuple(prompt_features.shape)
                )
            )
        if image_features.shape[-1] != prompt_features.shape[-1]:
            raise ValueError("Image and prompt feature dimensions must match")
        if labels.numel() == 0:
            return
        if labels.min().item() < 0 or labels.max().item() >= self.num_classes:
            raise ValueError("SCAS labels fall outside the configured class range")

        images = _l2_normalize(image_features.float())
        prompts = _l2_normalize(prompt_features.float())
        similarities = torch.einsum("bd,cpd->bcp", images, prompts)

        batch_index = torch.arange(labels.shape[0], device=labels.device)
        positive = similarities[batch_index, labels]
        negative_scores = similarities.clone()
        negative_scores[batch_index, labels] = torch.finfo(
            negative_scores.dtype
        ).min
        hard_negative = negative_scores.max(dim=1).values
        evidence = positive - self.negative_weight * hard_negative

        # Per-sample centering removes global image/prompt affinity while
        # preserving the relative ranking among the prompt descriptions.
        evidence = evidence - evidence.mean(dim=1, keepdim=True)
        self.evidence_sum.index_add_(0, labels, evidence)
        self.class_count.index_add_(
            0,
            labels,
            torch.ones_like(labels, dtype=self.class_count.dtype),
        )
        self.update_count.add_(1)

        if self.version in {"v2", "v3"}:
            self._support_features.append(images.detach().cpu())
            self._support_labels.append(labels.detach().long().cpu())

    def _prompt_weights_from_stats(
        self,
        evidence_sum: torch.Tensor,
        class_count: torch.Tensor,
    ) -> torch.Tensor:
        counts = class_count.unsqueeze(1)
        mean_evidence = evidence_sum / counts.clamp_min(1.0)
        logits = mean_evidence / self.temperature

        if 0 < self.topk < self.num_prompts:
            top_indices = logits.topk(self.topk, dim=1).indices
            keep = torch.zeros_like(logits, dtype=torch.bool)
            keep.scatter_(1, top_indices, True)
            logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)

        adaptive = torch.softmax(logits, dim=1)
        uniform = torch.full_like(adaptive, 1.0 / self.num_prompts)
        reliability = counts / (counts + self.prior_count)
        reliability = torch.where(counts > 0, reliability, torch.zeros_like(reliability))
        return reliability * adaptive + (1.0 - reliability) * uniform

    def prompt_weights(self) -> torch.Tensor:
        """Return shrinkage-regularized class/prompt weights ``[C, P]``."""

        return self._prompt_weights_from_stats(
            self.evidence_sum,
            self.class_count,
        )

    def _validate_prompt_features(self, prompt_features: torch.Tensor) -> None:
        expected = (self.num_classes, self.num_prompts)
        if prompt_features.ndim != 3 or prompt_features.shape[:2] != expected:
            raise ValueError("prompt_features must have shape [C, P, D]")

    def _leave_one_out_embeddings(
        self,
        image: torch.Tensor,
        label: int,
        prompts: torch.Tensor,
        evidence_sum: torch.Tensor,
        class_count: torch.Tensor,
    ) -> torch.Tensor:
        """Build semantic embeddings without using the held-out sample."""

        similarities = torch.einsum("d,cpd->cp", image, prompts)
        positive = similarities[label]
        negative = similarities.clone()
        negative[label] = torch.finfo(negative.dtype).min
        hard_negative = negative.max(dim=0).values
        heldout_evidence = positive - self.negative_weight * hard_negative
        heldout_evidence = heldout_evidence - heldout_evidence.mean()

        loo_sum = evidence_sum.clone()
        loo_count = class_count.clone()
        loo_sum[label] -= heldout_evidence
        loo_count[label] = (loo_count[label] - 1.0).clamp_min(0.0)
        loo_weights = self._prompt_weights_from_stats(loo_sum, loo_count)
        return _l2_normalize(
            torch.einsum("cp,cpd->cd", loo_weights, prompts)
        )

    def _gate_from_lcb(
        self,
        utility_lcb: torch.Tensor,
        support_count: torch.Tensor,
    ) -> torch.Tensor:
        class_gate = torch.zeros_like(utility_lcb)
        for class_index in range(self.num_classes):
            count = float(support_count[class_index].item())
            if count < self.min_support_count:
                continue
            positive_utility = utility_lcb[class_index] - self.min_utility
            if self.version == "v3":
                # v3 already uses a jackknife LCB plus a hard collateral-harm
                # veto. Once that conservative test passes, use the complete
                # shot-shrunk budget; applying another sigmoid would suppress
                # a valid branch twice and make the residual ineffectual.
                evidence_gate = (positive_utility > 0).to(
                    dtype=utility_lcb.dtype
                )
            else:
                evidence_gate = (
                    2.0
                    * torch.sigmoid(
                        positive_utility / self.utility_temperature
                    )
                    - 1.0
                ).clamp(min=0.0, max=1.0)
            support_reliability = count / (count + self.prior_count)
            class_gate[class_index] = (
                self.max_gate * support_reliability * evidence_gate
            )
        return class_gate

    def _soft_metrics(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return differentiable macro-F1, balanced accuracy, and recalls."""

        probabilities = torch.softmax(logits.float(), dim=1)
        targets = F.one_hot(labels, num_classes=self.num_classes).float()
        true_positive = (probabilities * targets).sum(dim=0)
        predicted_positive = probabilities.sum(dim=0)
        support = targets.sum(dim=0)
        precision = true_positive / predicted_positive.clamp_min(1e-8)
        recall = true_positive / support.clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
        return f1.mean(), recall.mean(), recall

    def _global_utility(
        self,
        base_logits: torch.Tensor,
        candidate_logits: torch.Tensor,
        labels: torch.Tensor,
        class_index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        base_f1, base_balanced, base_recall = self._soft_metrics(
            base_logits, labels
        )
        candidate_f1, candidate_balanced, candidate_recall = self._soft_metrics(
            candidate_logits, labels
        )
        macro_gain = candidate_f1 - base_f1
        balanced_gain = candidate_balanced - base_balanced
        # Soft recall is already represented by macro-F1 and balanced
        # accuracy. Reusing it as the harm term would double-penalize the
        # probability mass competition that necessarily occurs when one
        # class logit changes. The safety veto therefore counts only actual
        # decision flips, expressed as hard per-class recall loss.
        base_predictions = base_logits.argmax(dim=1)
        candidate_predictions = candidate_logits.argmax(dim=1)
        hard_base_recall = []
        hard_candidate_recall = []
        for index in range(self.num_classes):
            mask = labels == index
            count = mask.sum().clamp_min(1)
            hard_base_recall.append(
                (base_predictions[mask] == index).float().sum() / count
            )
            hard_candidate_recall.append(
                (candidate_predictions[mask] == index).float().sum() / count
            )
        hard_base_recall = torch.stack(hard_base_recall)
        hard_candidate_recall = torch.stack(hard_candidate_recall)
        recall_harm = (
            hard_base_recall - hard_candidate_recall
        ).clamp_min(0.0)
        other_mask = torch.ones(
            self.num_classes, dtype=torch.bool, device=recall_harm.device
        )
        other_mask[class_index] = False
        other_harm = recall_harm[other_mask].max()
        utility = (
            macro_gain
            + self.utility_balanced_accuracy_weight * balanced_gain
            - self.utility_harm_weight * other_harm
        )
        return utility, macro_gain, balanced_gain, other_harm

    @torch.no_grad()
    def _finalize_v3(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        prompts: torch.Tensor,
        evidence_sum: torch.Tensor,
        class_count: torch.Tensor,
        scale: float,
    ) -> None:
        """Estimate globally safe class gates from leave-one-out predictions."""

        base_embeddings = _l2_normalize(prompts.mean(dim=1))
        base_rows: List[torch.Tensor] = []
        candidate_rows: List[torch.Tensor] = []
        class_indices = torch.arange(self.num_classes)

        for sample_index in range(support_features.shape[0]):
            label = int(support_labels[sample_index].item())
            image = support_features[sample_index]
            scas_embeddings = self._leave_one_out_embeddings(
                image,
                label,
                prompts,
                evidence_sum,
                class_count,
            )
            base_logits = scale * image @ base_embeddings.t()
            scas_logits = scale * image @ scas_embeddings.t()
            candidates = base_logits.unsqueeze(0).repeat(self.num_classes, 1)
            # Audit the strongest intervention that v3 can actually apply,
            # rather than an unrealistically complete teacher replacement.
            # The learned gate is no larger than ``max_gate``, so this remains
            # a conservative upper-bound audit of collateral class harm.
            candidates[class_indices, class_indices] = (
                base_logits[class_indices]
                + self.max_gate
                * (scas_logits[class_indices] - base_logits[class_indices])
            )
            base_rows.append(base_logits)
            candidate_rows.append(candidates)

        base_matrix = torch.stack(base_rows, dim=0)
        # [N, C(candidate), C(logit)] -> [C(candidate), N, C(logit)]
        candidate_matrix = torch.stack(candidate_rows, dim=0).permute(1, 0, 2)
        utility_mean = torch.zeros(self.num_classes, dtype=torch.float32)
        utility_lcb = torch.zeros_like(utility_mean)
        macro_gain = torch.zeros_like(utility_mean)
        balanced_gain = torch.zeros_like(utility_mean)
        other_harm = torch.zeros_like(utility_mean)
        jackknife_se = torch.zeros_like(utility_mean)

        sample_count = int(support_labels.numel())
        for class_index in range(self.num_classes):
            utility, f1_gain, ba_gain, harm = self._global_utility(
                base_matrix,
                candidate_matrix[class_index],
                support_labels,
                class_index,
            )
            utility_mean[class_index] = utility
            macro_gain[class_index] = f1_gain
            balanced_gain[class_index] = ba_gain
            other_harm[class_index] = harm

            if sample_count > 2:
                jackknife_values = []
                for heldout_index in range(sample_count):
                    keep = torch.ones(sample_count, dtype=torch.bool)
                    keep[heldout_index] = False
                    value, _, _, _ = self._global_utility(
                        base_matrix[keep],
                        candidate_matrix[class_index, keep],
                        support_labels[keep],
                        class_index,
                    )
                    jackknife_values.append(value)
                jackknife = torch.stack(jackknife_values)
                jackknife_center = jackknife.mean()
                standard_error = torch.sqrt(
                    (sample_count - 1.0)
                    / sample_count
                    * ((jackknife - jackknife_center) ** 2).sum()
                )
            else:
                standard_error = torch.zeros((), dtype=torch.float32)
            jackknife_se[class_index] = standard_error
            utility_lcb[class_index] = (
                utility - self.utility_lcb_z * standard_error
            )

        class_gate = self._gate_from_lcb(utility_lcb, class_count)
        self.utility_mean.copy_(utility_mean.to(self.utility_mean.device))
        self.utility_lcb.copy_(utility_lcb.to(self.utility_lcb.device))
        self.class_gate.copy_(class_gate.to(self.class_gate.device))
        self.utility_macro_f1_gain.copy_(
            macro_gain.to(self.utility_macro_f1_gain.device)
        )
        self.utility_balanced_accuracy_gain.copy_(
            balanced_gain.to(self.utility_balanced_accuracy_gain.device)
        )
        self.utility_other_class_harm.copy_(
            other_harm.to(self.utility_other_class_harm.device)
        )
        self.utility_jackknife_se.copy_(
            jackknife_se.to(self.utility_jackknife_se.device)
        )

    @torch.no_grad()
    def apply_validation_veto(
        self,
        base_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Close support-proposed gates that fail on an independent split.

        The validation split never opens a gate. It only evaluates the
        strongest correction permitted by the already selected class gate and
        vetoes candidates whose jackknife utility LCB is non-positive or whose
        hard prediction recall harms another class.
        """

        if self.version != "v3" or not self.validation_veto:
            return
        if base_logits.ndim != 2 or base_logits.shape[1] != self.num_classes:
            raise ValueError("base_logits must have shape [N, C]")
        if teacher_logits.shape != base_logits.shape:
            raise ValueError("teacher_logits must match base_logits")
        if labels.ndim != 1 or labels.shape[0] != base_logits.shape[0]:
            raise ValueError("validation labels must have shape [N]")

        base_logits = base_logits.detach().float().cpu()
        teacher_logits = teacher_logits.detach().float().cpu()
        labels = labels.detach().long().cpu()
        validation_lcb = torch.zeros(self.num_classes, dtype=torch.float32)
        validation_harm = torch.zeros_like(validation_lcb)
        updated_gate = self.class_gate.detach().float().cpu().clone()
        sample_count = int(labels.numel())

        for class_index in range(self.num_classes):
            gate = float(updated_gate[class_index].item())
            if gate <= 0:
                continue
            candidate = base_logits.clone()
            candidate[:, class_index] = (
                base_logits[:, class_index]
                + gate
                * (
                    teacher_logits[:, class_index]
                    - base_logits[:, class_index]
                )
            )
            utility, _, _, harm = self._global_utility(
                base_logits, candidate, labels, class_index
            )
            if sample_count > 2:
                jackknife_values = []
                for heldout_index in range(sample_count):
                    keep = torch.ones(sample_count, dtype=torch.bool)
                    keep[heldout_index] = False
                    value, _, _, _ = self._global_utility(
                        base_logits[keep],
                        candidate[keep],
                        labels[keep],
                        class_index,
                    )
                    jackknife_values.append(value)
                jackknife = torch.stack(jackknife_values)
                center = jackknife.mean()
                standard_error = torch.sqrt(
                    (sample_count - 1.0)
                    / sample_count
                    * ((jackknife - center) ** 2).sum()
                )
            else:
                standard_error = torch.zeros((), dtype=torch.float32)
            lcb = utility - self.utility_lcb_z * standard_error
            validation_lcb[class_index] = lcb
            validation_harm[class_index] = harm
            if lcb <= self.min_validation_utility or harm > 0:
                updated_gate[class_index] = 0.0

        self.class_gate.copy_(updated_gate.to(self.class_gate.device))
        self.validation_utility_lcb.copy_(
            validation_lcb.to(self.validation_utility_lcb.device)
        )
        self.validation_other_class_harm.copy_(
            validation_harm.to(self.validation_other_class_harm.device)
        )

    @torch.no_grad()
    def finalize(
        self,
        prompt_features: torch.Tensor,
        logit_scale: float = 1.0,
    ) -> None:
        """Estimate conservative class-wise SCAS utility with leave-one-out.

        Version 2 evaluates every support sample using prompt weights computed
        without that sample. The gate opens only when the lower confidence
        bound of the SCAS loss improvement is positive. Version 3 instead
        evaluates class-isolated candidate corrections with leave-one-out soft
        Macro-F1 and balanced accuracy, penalizes collateral recall harm, and
        uses a jackknife lower confidence bound. Version 1 retains its original
        always-on behavior.
        """

        self._validate_prompt_features(prompt_features)
        if self.version == "v1":
            self.class_gate.fill_(1.0)
            self.finalized.fill_(1)
            return
        if self.finalized.item() > 0:
            return
        if not self._support_features:
            self.finalized.fill_(1)
            return

        support_features = torch.cat(self._support_features, dim=0).float()
        support_labels = torch.cat(self._support_labels, dim=0).long()
        prompts = _l2_normalize(prompt_features.detach().float().cpu())
        evidence_sum = self.evidence_sum.detach().float().cpu()
        class_count = self.class_count.detach().float().cpu()
        base_embeddings = _l2_normalize(prompts.mean(dim=1))
        scale = max(float(logit_scale), 1e-6)

        if self.version == "v3":
            self._finalize_v3(
                support_features,
                support_labels,
                prompts,
                evidence_sum,
                class_count,
                scale,
            )
            self.finalized.fill_(1)
            self._support_features.clear()
            self._support_labels.clear()
            return

        class_utilities: List[List[float]] = [
            [] for _ in range(self.num_classes)
        ]
        for sample_index in range(support_features.shape[0]):
            label = int(support_labels[sample_index].item())
            image = support_features[sample_index]

            scas_embeddings = self._leave_one_out_embeddings(
                image,
                label,
                prompts,
                evidence_sum,
                class_count,
            )

            target = torch.tensor([label], dtype=torch.long)
            base_logits = scale * image.unsqueeze(0) @ base_embeddings.t()
            scas_logits = scale * image.unsqueeze(0) @ scas_embeddings.t()
            base_loss = F.cross_entropy(base_logits, target)
            scas_loss = F.cross_entropy(scas_logits, target)
            class_utilities[label].append(
                float((base_loss - scas_loss).item())
            )

        utility_mean = torch.zeros(self.num_classes, dtype=torch.float32)
        utility_lcb = torch.zeros_like(utility_mean)
        for class_index, values in enumerate(class_utilities):
            if not values:
                continue
            utilities = torch.tensor(values, dtype=torch.float32)
            mean = utilities.mean()
            std = (
                utilities.std(unbiased=True)
                if utilities.numel() > 1
                else torch.zeros((), dtype=utilities.dtype)
            )
            lcb = mean - self.utility_lcb_z * std / utilities.numel() ** 0.5
            utility_mean[class_index] = mean
            utility_lcb[class_index] = lcb

        class_gate = self._gate_from_lcb(utility_lcb, class_count)

        self.utility_mean.copy_(utility_mean.to(self.utility_mean.device))
        self.utility_lcb.copy_(utility_lcb.to(self.utility_lcb.device))
        self.class_gate.copy_(class_gate.to(self.class_gate.device))
        self.finalized.fill_(1)
        self._support_features.clear()
        self._support_labels.clear()

    def raw_selected_embeddings(
        self, prompt_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the un-gated support-selected semantic representation."""

        self._validate_prompt_features(prompt_features)
        weights = self.prompt_weights().to(
            device=prompt_features.device, dtype=prompt_features.dtype
        )
        selected = torch.einsum("cp,cpd->cd", weights, prompt_features)
        return _l2_normalize(selected), weights

    def effective_gate(self) -> torch.Tensor:
        """Return the semantic gate used by both KD and alignment losses."""

        if self.version == "v1":
            return torch.ones_like(self.class_gate)
        if self.finalized.item() == 0:
            return torch.zeros_like(self.class_gate)
        return self.class_gate

    def selected_embeddings(
        self,
        prompt_features: torch.Tensor,
        base_embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate prompt features and apply the v2/v3 utility gate."""

        raw_selected, weights = self.raw_selected_embeddings(prompt_features)
        if self.version == "v1":
            return raw_selected, weights
        if base_embeddings is None:
            base_embeddings = _l2_normalize(prompt_features.mean(dim=1))
        else:
            base_embeddings = _l2_normalize(base_embeddings)
        gate = self.effective_gate().to(
            device=prompt_features.device,
            dtype=prompt_features.dtype,
        ).unsqueeze(1)
        selected = base_embeddings + gate * (raw_selected - base_embeddings)
        return _l2_normalize(selected), weights

    def diagnostics(self) -> Dict[str, float]:
        """Return lightweight statistics for experiment logs."""

        weights = self.prompt_weights()
        entropy = -(weights.clamp_min(1e-12).log() * weights).sum(dim=1)
        normalized_entropy = entropy / torch.log(
            torch.tensor(
                float(self.num_prompts),
                device=entropy.device,
                dtype=entropy.dtype,
            )
        ).clamp_min(1e-12)
        return {
            "support_count_min": float(self.class_count.min().item()),
            "support_count_max": float(self.class_count.max().item()),
            "weight_entropy_mean": float(normalized_entropy.mean().item()),
            "weight_max_mean": float(weights.max(dim=1).values.mean().item()),
            "updates": float(self.update_count.item()),
            "finalized": float(self.finalized.item()),
            "gate_min": float(self.effective_gate().min().item()),
            "gate_mean": float(self.effective_gate().mean().item()),
            "gate_max": float(self.effective_gate().max().item()),
            "utility_mean": float(self.utility_mean.mean().item()),
            "utility_lcb_min": float(self.utility_lcb.min().item()),
            "utility_lcb_mean": float(self.utility_lcb.mean().item()),
            "utility_lcb_max": float(self.utility_lcb.max().item()),
            "utility_macro_f1_gain_mean": float(
                self.utility_macro_f1_gain.mean().item()
            ),
            "utility_balanced_accuracy_gain_mean": float(
                self.utility_balanced_accuracy_gain.mean().item()
            ),
            "utility_other_class_harm_max": float(
                self.utility_other_class_harm.max().item()
            ),
            "utility_jackknife_se_mean": float(
                self.utility_jackknife_se.mean().item()
            ),
            "validation_utility_lcb_min": float(
                self.validation_utility_lcb.min().item()
            ),
            "validation_utility_lcb_mean": float(
                self.validation_utility_lcb.mean().item()
            ),
            "validation_utility_lcb_max": float(
                self.validation_utility_lcb.max().item()
            ),
            "validation_other_class_harm_max": float(
                self.validation_other_class_harm.max().item()
            ),
        }

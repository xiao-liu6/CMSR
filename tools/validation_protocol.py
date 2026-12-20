"""Validation-protocol guards for reproducible few-shot experiments."""

from __future__ import annotations


def validate_validation_protocol(cfg) -> None:
    """Globally prohibit full official validation in future experiments.

    Every few-shot experiment must retain the published BiomedCoOp validation
    sampling rule: at most ``min(NUM_SHOTS, 4)`` labelled examples per class.
    The independent test split is the only source of final reported metrics.
    """

    full_for_fusion = bool(cfg.DATASET.FULL_VALIDATION_FOR_FUSION)
    full_for_selection = bool(cfg.DATASET.FULL_VALIDATION_FOR_SELECTION)

    if full_for_fusion or full_for_selection:
        raise ValueError(
            "Full official validation is disabled for all experiments. Set "
            "DATASET.FULL_VALIDATION_FOR_FUSION=False and "
            "DATASET.FULL_VALIDATION_FOR_SELECTION=False. Validation must "
            "contain min(NUM_SHOTS, 4) samples per class; report final "
            "results only on the independent test split."
        )

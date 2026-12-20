"""Frozen-feature CDPS adaptation, not a new algorithm or a trainable trainer.

Adapted from VICO-UoE/CDPS, commit 6d78d385002a2220a96a9fbccaa38e4e456f5ebc.
Copyright (c) 2026 Visual Computing (VICO) Group. MIT license: see
CDPS_LICENSE.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def _centered_rms(scores):
    scores = torch.as_tensor(scores).float()
    if scores.ndim != 2 or not torch.isfinite(scores).all():
        raise ValueError("calibration scores must be a finite matrix")
    centered = scores - scores.mean(dim=-1, keepdim=True)
    return centered.square().mean().sqrt()


@torch.no_grad()
def build_prototypes(global_features, labels, classes=None, shrinkage=0.9, var_floor=1e-4):
    """Build normalized class prototypes and diagonal shrinkage variances."""
    g = torch.as_tensor(global_features).detach().float()
    y = torch.as_tensor(labels, device=g.device).long()
    if g.ndim != 2 or len(g) != len(y) or not torch.isfinite(g).all():
        raise ValueError("invalid prototype support features")
    if (g.norm(dim=-1) < 1e-8).any():
        raise ValueError("zero-length prototype support feature")
    g = F.normalize(g, dim=-1)
    classes = int(y.max())+1 if classes is None else int(classes)
    if classes < 2 or sorted(y.unique().tolist()) != list(range(classes)):
        raise ValueError("prototype labels must be contiguous classes")
    if not 0 <= shrinkage <= 1 or var_floor <= 0:
        raise ValueError("invalid prototype shrinkage or variance floor")
    pooled = (g-g.mean(0, keepdim=True)).square().mean(0).clamp_min(var_floor)
    means, variances = [], []
    for c in range(classes):
        values = g[y == c]
        mean = F.normalize(values.mean(0), dim=0)
        within = (values-mean).square().mean(0) if len(values) > 1 else pooled
        variance = (shrinkage*pooled+(1-shrinkage)*within).clamp_min(var_floor)
        means.append(mean)
        variances.append(variance)
    return dict(prototypes=torch.stack(means), variances=torch.stack(variances), classes=classes)


@torch.no_grad()
def prototype_scores(global_features, prototypes, variances):
    """Negative diagonal Mahalanobis scores for the support prototype X."""
    q = torch.as_tensor(global_features).detach().float()
    mu = torch.as_tensor(prototypes, device=q.device).float()
    var = torch.as_tensor(variances, device=q.device).float()
    if q.ndim != 2 or mu.ndim != 2 or var.shape != mu.shape or q.shape[1] != mu.shape[1]:
        raise ValueError("prototype/query feature dimensions differ")
    if not torch.isfinite(q).all() or not torch.isfinite(mu).all() or not torch.isfinite(var).all():
        raise ValueError("nonfinite prototype score inputs")
    q = F.normalize(q, dim=-1)
    return -((q[:, None, :]-mu[None, :, :]).square()/var[None, :, :]).mean(-1)


@torch.no_grad()
def fit_srm(features, labels, global_logits):
    """Return prototypes and the support-only leave-one-out temperature."""
    features = features.float()
    y = labels.to(features.device).long()
    built = build_prototypes(features, y)
    if global_logits.shape != (len(y), built['classes']):
        raise ValueError('Support labels and text classes differ')
    if min(torch.bincount(y).tolist()) < 2:
        return built, 1.0
    loo = []
    for i in range(len(y)):
        keep = [j for j in range(len(y)) if j != i]
        deleted = build_prototypes(features[keep], y[keep], classes=built["classes"])
        loo.append(prototype_scores(features[i:i+1], deleted["prototypes"],
                                    deleted["variances"])[0])
    loo = torch.stack(loo)
    global_logits = torch.as_tensor(global_logits, device=loo.device).float()
    if global_logits.shape != loo.shape or not torch.isfinite(global_logits).all():
        raise ValueError("invalid support logits for prototype residual")
    local_rms = _centered_rms(loo)
    global_rms = _centered_rms(global_logits)
    base_temperature = (global_rms/local_rms).clamp(0.05, 100.) if float(local_rms) > 1e-8 else torch.tensor(1., device=loo.device)
    temperatures = (base_temperature*torch.tensor([.25, .5, 1., 2., 4.], device=loo.device)).clamp(.05, 100.)
    temp_choices = []
    for temperature in temperatures:
        correct = int((loo*temperature).softmax(-1).argmax(-1).eq(y).sum())
        temp_choices.append(dict(temperature=float(temperature), correct=correct))
    chosen_temperature = max(temp_choices, key=lambda r: (r["correct"],
                                                           -abs(math.log(r["temperature"]/float(base_temperature)))))
    return built, chosen_temperature['temperature']


def predict_srm(state, features):
    built, temperature = state
    scores = prototype_scores(features, built['prototypes'], built['variances'])
    return (scores * temperature).softmax(-1)

"""Support-calibrated global spectral selection for Static-SVF.

The selector uses only the few-shot training support set.  It estimates a
class-balanced, per-example RMS gradient for every singular value, normalizes
each projection by its pretrained spectral scale, and spends one fixed budget
across the image and text towers.  The resulting indices are query-invariant
and are stored in a human-readable manifest.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .svfm import SVF_ADAPTER_TYPES, iter_svfm_adapters


SELECTION_FORMAT_VERSION = 1


def named_svfm_adapters(module: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return each attached adapter once using stable module names."""

    seen = set()
    result = []
    for name, child in module.named_modules():
        if isinstance(child, SVF_ADAPTER_TYPES) and id(child) not in seen:
            seen.add(id(child))
            result.append((getattr(child, "spectral_name", name), child))
    return result


def _tower(name: str) -> str:
    padded = f".{name.lower()}."
    if ".visual." in padded or ".image_encoder." in padded:
        return "image"
    if ".text." in padded or ".text_encoder." in padded:
        return "text"
    raise ValueError(f"cannot infer image/text tower from adapter name: {name}")


def _spectral_scale(adapter: nn.Module) -> Tensor:
    """Projection-level scale broadcast to each spectral coordinate."""

    initial = adapter.initial_singular_values.detach().float().cpu()
    if initial.ndim == 1:
        scale = initial.norm() / math.sqrt(float(max(1, initial.numel())))
        return torch.full_like(initial, scale.clamp_min(1.0e-12))
    if initial.ndim == 2:
        scale = initial.norm(dim=1, keepdim=True) / math.sqrt(
            float(max(1, initial.shape[1]))
        )
        return scale.clamp_min(1.0e-12).expand_as(initial)
    raise ValueError("SVF spectra must be rank-1 or rank-2 tensors")


@contextmanager
def _preserve_calibration_state(module: nn.Module, loader, seed: int):
    """Isolate model mode, RNG, sampler generator and requires-grad flags."""

    was_training = module.training
    requires_grad = {id(parameter): parameter.requires_grad for parameter in module.parameters()}
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    generators = []
    candidates = [
        getattr(loader, "generator", None),
        getattr(getattr(loader, "sampler", None), "generator", None),
        getattr(
            getattr(getattr(loader, "batch_sampler", None), "sampler", None),
            "generator",
            None,
        ),
    ]
    for generator in candidates:
        if generator is not None and all(generator is not item[0] for item in generators):
            generators.append((generator, generator.get_state().clone()))

    try:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        for adapter in iter_svfm_adapters(module):
            if adapter.selected_singular_values is not None:
                raise RuntimeError("calibration must run before sparse selection")
            adapter.singular_values.requires_grad_(True)
        yield
    finally:
        for parameter in module.parameters():
            parameter.requires_grad_(requires_grad.get(id(parameter), parameter.requires_grad))
        module.train(was_training)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        for generator, state in generators:
            generator.set_state(state)


def _gradient_scores(
    module: nn.Module,
    support_loader: Iterable,
    forward_batch: Callable[[object], Tuple[Tensor, Tensor]],
    *,
    method: str,
    calibration_views: int,
    seed: int,
) -> Tuple[Dict[str, Tensor], Dict[int, int]]:
    adapters = named_svfm_adapters(module)
    names = [name for name, _ in adapters]
    parameters = [adapter.singular_values for _, adapter in adapters]
    per_class_sum: Dict[int, List[Tensor]] = {}
    per_class_square: Dict[int, List[Tensor]] = {}
    class_counts: Dict[int, int] = {}

    with _preserve_calibration_state(module, support_loader, seed):
        for _view_index in range(int(calibration_views)):
            for batch in support_loader:
                logits, labels = forward_batch(batch)
                if logits.ndim != 2 or labels.ndim != 1:
                    raise ValueError("calibration forward must return logits [B,C] and labels [B]")
                if logits.shape[0] != labels.shape[0]:
                    raise ValueError("calibration logits and labels have different batch sizes")
                losses = F.cross_entropy(logits.float(), labels, reduction="none")
                for sample_index, loss in enumerate(losses):
                    gradients = torch.autograd.grad(
                        loss,
                        parameters,
                        retain_graph=sample_index + 1 < losses.numel(),
                        allow_unused=True,
                    )
                    label = int(labels[sample_index].detach().cpu().item())
                    if label not in per_class_sum:
                        per_class_sum[label] = [
                            torch.zeros_like(parameter, device="cpu", dtype=torch.float64)
                            for parameter in parameters
                        ]
                        per_class_square[label] = [
                            torch.zeros_like(parameter, device="cpu", dtype=torch.float64)
                            for parameter in parameters
                        ]
                        class_counts[label] = 0
                    class_counts[label] += 1
                    for index, gradient in enumerate(gradients):
                        if gradient is None:
                            continue
                        value = gradient.detach().to(device="cpu", dtype=torch.float64)
                        per_class_sum[label][index].add_(value)
                        per_class_square[label][index].add_(value.square())

    if not class_counts:
        raise RuntimeError("the support loader produced no calibration samples")

    scores = {}
    classes = sorted(class_counts)
    for index, (name, adapter) in enumerate(adapters):
        if method == "support_rms":
            class_moments = [
                per_class_square[label][index] / float(class_counts[label])
                for label in classes
            ]
            score = torch.stack(class_moments).mean(dim=0).sqrt()
        elif method == "raw_gradient":
            # Deliberately retains signed averaging as a weaker ablation.
            class_means = [
                per_class_sum[label][index] / float(class_counts[label])
                for label in classes
            ]
            score = torch.stack(class_means).mean(dim=0).abs()
        else:
            raise ValueError(f"unsupported gradient score: {method}")
        scores[name] = (score.float() * _spectral_scale(adapter)).flatten()
    return scores, class_counts


def compute_selection_scores(
    module: nn.Module,
    support_loader: Iterable,
    forward_batch: Callable[[object], Tuple[Tensor, Tensor]],
    *,
    method: str = "support_rms",
    calibration_views: int = 1,
    seed: int = 1,
) -> Tuple[Dict[str, Tensor], Dict[int, int]]:
    """Compute comparable scores for every attached spectral coordinate."""

    adapters = named_svfm_adapters(module)
    if not adapters:
        raise RuntimeError("no SVF adapters are attached")
    if method in {"support_rms", "raw_gradient"}:
        return _gradient_scores(
            module,
            support_loader,
            forward_batch,
            method=method,
            calibration_views=calibration_views,
            seed=seed,
        )
    if method == "magnitude":
        return {
            name: adapter.initial_singular_values.detach().float().cpu().abs().flatten()
            for name, adapter in adapters
        }, {}
    if method == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        return {
            name: torch.rand(
                adapter.initial_singular_values.numel(), generator=generator
            )
            for name, adapter in adapters
        }, {}
    raise ValueError(f"unknown spectral selection method: {method}")


def _top_budget(
    entries: List[Tuple[str, Tensor]],
    ratio: float,
) -> Dict[str, List[int]]:
    result = {name: [] for name, _ in entries}
    if not entries:
        return result
    lengths = [int(score.numel()) for _, score in entries]
    total = sum(lengths)
    budget = 0 if ratio == 0.0 else min(total, int(math.ceil(total * ratio)))
    if budget == 0:
        return result
    flat = torch.cat([score.detach().float().cpu().flatten() for _, score in entries])
    if not torch.isfinite(flat).all():
        raise RuntimeError("non-finite spectral selection score")
    order = torch.argsort(flat, descending=True, stable=True)[:budget]
    offsets = []
    cursor = 0
    for length in lengths:
        offsets.append(cursor)
        cursor += length
    for global_index in order.tolist():
        for item_index in range(len(entries) - 1, -1, -1):
            if global_index >= offsets[item_index]:
                name = entries[item_index][0]
                result[name].append(global_index - offsets[item_index])
                break
    for indices in result.values():
        indices.sort()
    return result


def select_global_budget(
    module: nn.Module,
    scores: Mapping[str, Tensor],
    *,
    budget_ratio: float,
    budget_scope: str = "global",
) -> Dict[str, List[int]]:
    """Select a deterministic global or per-tower top spectral budget."""

    if not 0.0 <= budget_ratio <= 1.0:
        raise ValueError("budget_ratio must be in [0, 1]")
    adapters = named_svfm_adapters(module)
    expected = {name for name, _ in adapters}
    if set(scores) != expected:
        missing = sorted(expected - set(scores))
        extra = sorted(set(scores) - expected)
        raise ValueError(f"score/adapter mismatch; missing={missing}, extra={extra}")
    entries = [(name, scores[name]) for name, _ in adapters]
    if budget_scope == "global":
        return _top_budget(entries, float(budget_ratio))
    if budget_scope == "per_tower":
        selected = {name: [] for name, _ in entries}
        for tower in ("image", "text"):
            group = [item for item in entries if _tower(item[0]) == tower]
            selected.update(_top_budget(group, float(budget_ratio)))
        return selected
    raise ValueError("budget_scope must be global or per_tower")


def build_selection_manifest(
    module: nn.Module,
    selected: Mapping[str, List[int]],
    *,
    score_method: str,
    budget_ratio: float,
    budget_scope: str,
    calibration_views: int,
    selection_seed: int,
    class_counts: Mapping[int, int],
) -> Dict[str, object]:
    adapters = named_svfm_adapters(module)
    adapter_records = {}
    for name, adapter in adapters:
        indices = [int(value) for value in selected[name]]
        adapter_records[name] = {
            "shape": list(adapter.initial_singular_values.shape),
            "tower": _tower(name),
            "selected_indices": indices,
            "selected_count": len(indices),
        }
    total = sum(int(adapter.initial_singular_values.numel()) for _, adapter in adapters)
    selected_total = sum(record["selected_count"] for record in adapter_records.values())
    return {
        "format_version": SELECTION_FORMAT_VERSION,
        "method": "Support-Calibrated Static-SVF",
        "score_method": score_method,
        "budget_ratio": float(budget_ratio),
        "budget_scope": budget_scope,
        "calibration_views": int(calibration_views),
        "selection_seed": int(selection_seed),
        "class_counts": {str(key): int(value) for key, value in sorted(class_counts.items())},
        "total_singular_values": total,
        "selected_singular_values": selected_total,
        "adapters": adapter_records,
    }


def save_selection_manifest(manifest: Mapping[str, object], path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def load_selection_manifest(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != SELECTION_FORMAT_VERSION:
        raise ValueError(
            f"unsupported spectral selection manifest version: "
            f"{manifest.get('format_version')}"
        )
    return manifest


def apply_selection_manifest(module: nn.Module, manifest: Mapping[str, object]) -> None:
    """Validate and apply a manifest before optimizer/checkpoint creation."""

    adapters = named_svfm_adapters(module)
    records = manifest.get("adapters")
    if not isinstance(records, dict):
        raise ValueError("selection manifest has no adapter mapping")
    names = {name for name, _ in adapters}
    if set(records) != names:
        raise ValueError("selection manifest does not match the attached model")
    selected_total = 0
    for name, adapter in adapters:
        record = records[name]
        if list(adapter.initial_singular_values.shape) != record.get("shape"):
            raise ValueError(f"selection manifest shape mismatch for {name}")
        indices = torch.tensor(record.get("selected_indices", []), dtype=torch.long)
        adapter.select_singular_values(indices)
        selected_total += int(indices.numel())
    if selected_total != int(manifest.get("selected_singular_values", -1)):
        raise ValueError("selection manifest selected-count mismatch")


def calibrate_or_load_selection(
    module: nn.Module,
    support_loader: Iterable,
    forward_batch: Callable[[object], Tuple[Tensor, Tensor]],
    *,
    score_method: str,
    budget_ratio: float,
    budget_scope: str,
    calibration_views: int,
    selection_seed: int,
    manifest_path: Optional[str] = None,
) -> Tuple[Dict[str, object], bool]:
    """Load an existing mask or calibrate, persist, and apply a new one."""

    if manifest_path and os.path.isfile(manifest_path):
        manifest = load_selection_manifest(manifest_path)
        expected = {
            "score_method": score_method,
            "budget_ratio": float(budget_ratio),
            "budget_scope": budget_scope,
            "calibration_views": int(calibration_views),
            "selection_seed": int(selection_seed),
        }
        mismatches = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatches:
            raise ValueError(f"selection manifest/config mismatch: {mismatches}")
        apply_selection_manifest(module, manifest)
        return manifest, True

    scores, class_counts = compute_selection_scores(
        module,
        support_loader,
        forward_batch,
        method=score_method,
        calibration_views=calibration_views,
        seed=selection_seed,
    )
    selected = select_global_budget(
        module,
        scores,
        budget_ratio=budget_ratio,
        budget_scope=budget_scope,
    )
    manifest = build_selection_manifest(
        module,
        selected,
        score_method=score_method,
        budget_ratio=budget_ratio,
        budget_scope=budget_scope,
        calibration_views=calibration_views,
        selection_seed=selection_seed,
        class_counts=class_counts,
    )
    if manifest_path:
        save_selection_manifest(manifest, manifest_path)
    apply_selection_manifest(module, manifest)
    return manifest, False

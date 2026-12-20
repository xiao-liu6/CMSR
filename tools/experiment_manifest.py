"""Write a compact, machine-readable provenance record for every run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from tools.split_protocol import official_split_spec, resolve_split_protocol


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_split(cfg) -> Path | None:
    name = str(cfg.DATASET.NAME)
    directory = Path(str(cfg.DATASET.ROOT)).expanduser() / name
    split_path, _ = resolve_split_protocol(cfg, str(directory), f"split_{name}.json")
    return Path(split_path)


def write_experiment_manifest(cfg, args) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(str(cfg.OUTPUT_DIR)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_text = cfg.dump()
    split_path = _find_split(cfg)
    source_candidates = {name: repo_root / name for name in ('train.py', 'reproduce.py',
        'Dassl.pytorch/dassl/engine/trainer.py', 'open_clip/src/open_clip/timm_model.py')}
    for folder in ('trainers', 'tools'):
        for path in (repo_root / folder).rglob('*.py'):
            source_candidates[path.relative_to(repo_root).as_posix()] = path
    source_hashes = {
        name: _sha256(path)
        for name, path in source_candidates.items()
        if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "trainer": str(cfg.TRAINER.NAME),
        "dataset": str(cfg.DATASET.NAME),
        "num_shots": int(cfg.DATASET.NUM_SHOTS),
        "seed": int(cfg.SEED),
        "max_epoch": int(cfg.OPTIM.MAX_EPOCH),
        "train_batch_size": int(cfg.DATALOADER.TRAIN_X.BATCH_SIZE),
        "final_model": str(cfg.TEST.FINAL_MODEL),
        "evaluation_split": str(cfg.TEST.SPLIT),
        "validation_for_fusion": bool(cfg.DATASET.FULL_VALIDATION_FOR_FUSION),
        "validation_for_selection": bool(
            cfg.DATASET.FULL_VALIDATION_FOR_SELECTION
        ),
        "deterministic": {
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "deterministic_warn_only": bool(
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"
            ),
        },
        "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
        "split_file": str(split_path) if split_path else None,
        "split_sha256": _sha256(split_path) if split_path else None,
        "split_protocol": "biomedcoop_official_only_v1",
        "official_split": official_split_spec(str(cfg.DATASET.NAME)),
        "source_sha256": source_hashes,
        "runtime": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
        },
    }
    target = output_dir / "experiment_manifest.json"
    temporary = output_dir / "experiment_manifest.json.tmp"
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(target)
    return str(target)

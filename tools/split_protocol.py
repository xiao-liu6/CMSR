"""Accept only the author-published BiomedCoOp benchmark partitions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "configs/datasets/official_splits.json"


def canonical_split_digest(payload):
    """Ignore JSON whitespace/key ordering, preserving record ordering and labels."""
    serialized = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def official_split_spec(dataset_name):
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    try:
        return manifest["datasets"][dataset_name]
    except KeyError:
        raise ValueError(f"No approved BiomedCoOp split for {dataset_name}") from None


def validate_official_split(split_path, dataset_name):
    spec = official_split_spec(dataset_name)
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Published BiomedCoOp split not found: {path}. "
            f"Download the official JSON from {spec['source']}. "
            "Random train/val/test generation is disabled."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid official split JSON: {path}") from error
    digest = canonical_split_digest(payload)
    if digest != spec["canonical_json_sha256"]:
        raise ValueError(
            f"Only the published BiomedCoOp split is allowed for {dataset_name}: {path}. "
            "Image membership, order, labels, or class names differ from the official JSON. "
            f"Restore it from {spec['source']}."
        )
    return digest


def resolve_split_protocol(cfg, dataset_dir, default_filename):
    dataset_name = default_filename.removeprefix("split_").removesuffix(".json")
    configured = str(getattr(cfg.DATASET, "SPLIT_FILE", "")).strip()
    split_path = os.path.abspath(os.path.expanduser(
        configured or os.path.join(dataset_dir, default_filename)
    ))
    digest = validate_official_split(split_path, dataset_name)
    # Default paths and verified aliases share a cache bound to official content.
    # Legacy caches are never loaded by this protocol.
    cache_dir = os.path.join(dataset_dir, f"split_fewshot_official_{digest[:12]}")
    print(f"Verified official BiomedCoOp split: {split_path}")
    return split_path, cache_dir

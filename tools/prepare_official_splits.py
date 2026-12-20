"""Install or check the registered BiomedCoOp author-published split files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Dassl.pytorch")]

from tools.split_protocol import (
    MANIFEST_PATH, canonical_split_digest, validate_official_split,
)


def main():
    specs = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["datasets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--datasets", nargs="+", choices=sorted(specs), default=list(specs))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--restore-official", action="store_true")
    args = parser.parse_args()
    for name in args.datasets:
        spec = specs[name]
        target = args.data_root.resolve() / name / spec["filename"]
        if args.check_only or (target.is_file() and not args.restore_official):
            validate_official_split(target, name)
        else:
            import requests
            url = spec["source"].replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            content = response.content
            records = json.loads(content.decode("utf-8-sig"))
            if canonical_split_digest(records) != spec["canonical_json_sha256"]:
                raise ValueError(f"Downloaded {name} split differs from the approved official snapshot")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            validate_official_split(target, name)
        alias = target.with_name(f"split_{name}_original_v1.json")
        if not args.check_only:
            if not alias.exists() or args.restore_official:
                alias.write_bytes(target.read_bytes())
            validate_official_split(alias, name)
        print(f"{name}: official split verified {spec['counts']}")


if __name__ == "__main__":
    main()

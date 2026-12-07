#!/usr/bin/env python
"""Archive unintended replicate-1 chain logs from the Qwen uniform-list cells.

A resume at ``--replicate 1`` does not skip chains that are complete at
replicate 0; it starts every chain from hop 0 under replicate 1.  The 2026-12-06
Qwen resume therefore produced a full replicate-1 set in paraphrase and improve
and a partial one in take_inspiration.  Only the 19 repair chains in
``qwen_open_failures.txt`` are intended at replicate 1.

This tool moves every other ``MSG_*_chain_*_rep1.json`` out of the logs tree,
so the analysis falls back to the complete replicate-0 log.  The move is
reversible: the archive preserves the path and a manifest records the source,
target, size, and sha256.  Dry run by default.

    python scripts/tmp/archive_unintended_rep1.py \
        --data-root /data/.../echochains-vs-analysis \
        --targets scripts/tmp/qwen_open_failures.txt
    python scripts/tmp/archive_unintended_rep1.py ... --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

CELLS = (("paraphrase", "uniform_list"),
         ("improve", "uniform_list"),
         ("take_inspiration", "uniform_list"))
MODEL = "Qwen3-32B"
NAME_RE = re.compile(
    r"^MSG_(?P<seed>.+)_chain_(?P<chain>\d+)_rep1\.json$")


def fail(message: str) -> None:
    print(f"ABORT: {message}", file=sys.stderr)
    sys.exit(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_targets(path: Path) -> set[tuple[str, str, str, int]]:
    targets: set[tuple[str, str, str, int]] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            fail(f"{path}:{lineno}: expected 'task condition seed chain'")
        task, condition, seed, chain = parts
        targets.add((task, condition, seed, int(chain)))
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True,
                        help="the data root, e.g. "
                             "/data/fs201444/dp27730/data_export/"
                             "echochains-vs-analysis")
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=None,
                        help="default: <data-root>/data/confirmatory/"
                             "archive_unintended_rep1")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    targets = read_targets(args.targets)
    logs_root = args.data_root / "data" / "confirmatory" / "logs"
    archive_root = (args.archive_root
                    or args.data_root / "data" / "confirmatory"
                    / "archive_unintended_rep1")
    manifest = archive_root / "manifest.jsonl"
    if args.apply:
        archive_root.mkdir(parents=True, exist_ok=True)

    total = kept = moved = 0
    records: list[dict] = []
    for task, condition in CELLS:
        cell = logs_root / MODEL / "confirmatory" / task / condition
        rep1 = sorted(cell.glob("MSG_*_chain_*_rep1.json"))
        cell_moved = 0
        for path in rep1:
            match = NAME_RE.match(path.name)
            if match is None:
                continue
            total += 1
            key = (task, condition, match["seed"], int(match["chain"]))
            if key in targets:
                kept += 1
                continue
            target = archive_root / MODEL / "confirmatory" / task / condition / path.name
            if target.exists():
                print(f"warning: archive target already exists, skipping: {target}")
                continue
            if args.apply:
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256(path)
                size = path.stat().st_size
                shutil.move(str(path), str(target))
                records.append({
                    "time": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    "source": str(path),
                    "target": str(target),
                    "sha256": digest,
                    "size": size,
                })
            cell_moved += 1
            moved += 1
        print(f"{task}/{condition}: rep1={len(rep1)} "
              f"intended_kept={len(rep1) - cell_moved} "
              f"archived={cell_moved}")
    print(f"total rep1={total} intended kept={kept} archived={moved}")
    if not args.apply:
        print("dry run: nothing moved. rerun with --apply.")
        return
    with manifest.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"manifest: {manifest} ({len(records)} records)")


if __name__ == "__main__":
    main()

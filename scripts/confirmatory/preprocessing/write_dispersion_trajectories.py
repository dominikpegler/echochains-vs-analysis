#!/usr/bin/env python3
"""Preprocessing: confirmatory between-chain dispersion trajectories.

This script computes the primary between-chain dispersion measure at every hop
(0..200), not only the final hop. For each accepted chain (highest complete
replicate per seed x chain, dialogue seeds excluded by default), all hop texts
are embedded with ``all-mpnet-base-v2``. For every seed and hop, the script
computes the mean pairwise cosine distance (1 - cosine) among the five chains
of that seed.

Outputs (per cell):

    dispersion_trajectories.parquet
    dispersion_trajectories.meta.json

under

    $DATA_DIR/data/confirmatory/derived/dispersion_trajectories/<model>/<config>/<task>/<condition>/

plus a merged ``dispersion_trajectories_all.parquet``, ``coverage.json``, and
the seed-clustered cell-hop summary under
``$DATA_DIR/pub/confirmatory/dispersion_trajectories/dispersion_trajectories_summary.parquet``.

The hop-200 values reproduce ``full_dispersion_all.parquet`` from
``write_full_dispersion.py``.

Usage:
    python scripts/confirmatory/preprocessing/write_dispersion_trajectories.py --dry-run
    python scripts/confirmatory/preprocessing/write_dispersion_trajectories.py
    python scripts/confirmatory/preprocessing/write_dispersion_trajectories.py --force
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from dotenv import load_dotenv

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import write_stats_confirmatory as W  # noqa: E402
import write_entailment_rates as E  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"
TRAJECTORY_VERSION = "1"
DEFAULT_BATCH_SIZE = 128
DEFAULT_SEEDS_FILE = W.default_seeds_file()

TRAJECTORY_COLUMNS = [
    "model",
    "config",
    "task",
    "condition",
    "msg_id",
    "hop",
    "n_chains",
    "dispersion",
]


def get_paths():
    from echochain.utils import get_data_dir

    data_dir = Path(get_data_dir())
    return (
        data_dir / "data" / "confirmatory" / "logs",
        data_dir / "data" / "confirmatory" / "derived" / "dispersion_trajectories",
        data_dir / "pub" / "confirmatory" / "dispersion_trajectories",
    )


def is_current(cell: dict, *, exclude_dialogue: bool) -> tuple[bool, str]:
    parquet_path = cell["cell_dir"] / "dispersion_trajectories.parquet"
    meta_path = cell["cell_dir"] / "dispersion_trajectories.meta.json"
    if not parquet_path.exists() or not meta_path.exists():
        return False, "missing parquet or meta"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "unreadable meta"
    if meta.get("version") != TRAJECTORY_VERSION:
        return False, f"version {meta.get('version')} != {TRAJECTORY_VERSION}"
    if meta.get("embedding_model") != EMBEDDING_MODEL_NAME:
        return False, "embedding model changed"
    if bool(meta.get("dialogue_excluded")) != bool(exclude_dialogue):
        return False, "dialogue filter changed"
    if meta.get("candidates") != E.cell_signature(cell):
        return False, "source logs changed"
    return True, ""


def load_embedder(device: str):
    from echochain.embeddings import get_embedding_model

    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None
        has_cuda = False
    if device == "cuda" and not has_cuda:
        print("warning: CUDA requested but unavailable; using CPU")
        device = "cpu"
    if device == "auto":
        device = "cuda" if has_cuda else "cpu"
    model = get_embedding_model()
    if device != "cpu":
        model = model.to(device)
    model.eval()
    return model, device


def select_accepted_chains(cell: dict, logs_root: Path):
    """One validated chain per seed x chain; returns full hop texts."""
    records = []
    accepted_sources = []
    skipped = []
    n_hops = int(W.HOPS)
    for (seed, chain_idx), candidates in sorted(cell["pairs"].items()):
        chosen = None
        for cand in candidates:
            path = cand["path"]
            try:
                raw = path.read_bytes()
                chain = json.loads(raw)
            except (OSError, json.JSONDecodeError) as exc:
                skipped.append((path.name, f"unreadable ({exc.__class__.__name__})"))
                continue
            problem = W.validate_chain(
                chain, cell["model"], cell["task"], cell["condition"], seed
            )
            if problem is not None:
                skipped.append((path.name, problem))
                continue
            chosen = (cand, chain, raw)
            break
        if chosen is None:
            continue
        cand, chain, raw = chosen
        hops = {}
        for item in chain:
            if not isinstance(item, dict) or "hop" not in item or "text" not in item:
                continue
            hops[int(item["hop"])] = item["text"]
        if any(h not in hops for h in range(n_hops + 1)):
            skipped.append((cand["path"].name, "incomplete hop sequence"))
            continue
        accepted_sources.append(
            {
                "path": cand["path"].relative_to(logs_root).as_posix(),
                "msg_id": seed,
                "chain": int(chain_idx),
                "rep": int(cand["parsed"]["rep"]),
                "size": int(cand["size"]),
                "mtime_ns": int(cand["mtime_ns"]),
            }
        )
        records.append(
            {
                "msg_id": seed,
                "chain": int(chain_idx),
                "rep": int(cand["parsed"]["rep"]),
                "texts": [hops[h] for h in range(n_hops + 1)],
            }
        )
    return records, accepted_sources, skipped


def pairwise_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine distance for each hop of a seed.

    vectors has shape (n_chains, n_hops, n_dimensions).
    """
    n_chains, n_hops, _ = vectors.shape
    norms = np.linalg.norm(vectors, axis=2, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    iu = np.triu_indices(n_chains, k=1)
    distances = np.empty(n_hops, dtype=float)
    for hop in range(n_hops):
        sim = unit[:, hop, :] @ unit[:, hop, :].T
        distances[hop] = float((1.0 - sim[iu]).mean())
    return distances


def compute_cell(
    cell: dict,
    logs_root: Path,
    model,
    device: str,
    batch_size: int,
):
    records, accepted_sources, skipped = select_accepted_chains(cell, logs_root)
    for name, problem in skipped:
        print(f"  skip {name}: {problem}")
    if not records:
        return pd.DataFrame(columns=TRAJECTORY_COLUMNS), accepted_sources, skipped

    n_hops = int(W.HOPS) + 1
    by_seed: dict[str, list[dict]] = {}
    for rec in records:
        by_seed.setdefault(rec["msg_id"], []).append(rec)

    rows = []
    for seed, recs in sorted(by_seed.items()):
        if len(recs) != W.CHAINS_PER_SEED:
            continue
        recs = sorted(recs, key=lambda r: r["chain"])
        flat_texts = [text for rec in recs for text in rec["texts"]]
        emb = model.encode(
            flat_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        emb = np.asarray(emb, dtype=np.float32).reshape(
            len(recs), n_hops, -1
        )
        distances = pairwise_distance_matrix(emb)
        for hop, value in enumerate(distances):
            rows.append(
                {
                    "model": cell["model"],
                    "config": cell["config"],
                    "task": cell["task"],
                    "condition": cell["condition"],
                    "msg_id": seed,
                    "hop": int(hop),
                    "n_chains": len(recs),
                    "dispersion": float(value),
                }
            )
    df = pd.DataFrame(rows, columns=TRAJECTORY_COLUMNS)
    if len(df):
        df = df.sort_values(["msg_id", "hop"]).reset_index(drop=True)
    return df, accepted_sources, skipped


def _seed_ci(values: np.ndarray) -> tuple[float, float, float]:
    n = len(values)
    mean = float(np.mean(values))
    if n > 1:
        half = float(
            t_dist.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)
        )
    else:
        half = float("nan")
    return mean, mean - half, mean + half


def rebuild_exports(derived_root: Path, pub_dir: Path, seeds_df: pd.DataFrame):
    cell_files = sorted(
        derived_root.glob("*/*/*/*/dispersion_trajectories.parquet")
    )
    meta_files = sorted(
        derived_root.glob("*/*/*/*/dispersion_trajectories.meta.json")
    )
    if cell_files:
        merged = pd.concat(
            [pd.read_parquet(p) for p in cell_files], ignore_index=True
        )
        merged = merged.sort_values(
            ["model", "task", "condition", "msg_id", "hop"]
        ).reset_index(drop=True)
        W.atomic_write_parquet(
            merged, derived_root / "dispersion_trajectories_all.parquet"
        )
    else:
        merged = pd.DataFrame(columns=TRAJECTORY_COLUMNS)

    cells = []
    for meta_path in meta_files:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        parquet_path = meta_path.with_name("dispersion_trajectories.parquet")
        cell_df = pd.read_parquet(parquet_path) if parquet_path.exists() else None
        expected = E.expected_seeds_for_task(
            seeds_df, meta["task"], bool(meta.get("dialogue_excluded"))
        )
        cells.append(
            {
                "model": meta["model"],
                "config": meta["config"],
                "task": meta["task"],
                "condition": meta["condition"],
                "n_seeds": int(cell_df["msg_id"].nunique()) if cell_df is not None else 0,
                "expected_seeds": expected,
                "n_hops": int(cell_df["hop"].nunique()) if cell_df is not None else 0,
                "generated_at": meta.get("generated_at"),
            }
        )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "version": TRAJECTORY_VERSION,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "n_cells": len(cells),
        "total_rows": int(len(merged)),
        "cells": sorted(cells, key=lambda c: (c["model"], c["task"], c["condition"])),
    }
    W.atomic_write_text(
        derived_root / "coverage.json",
        json.dumps(payload, indent=2, ensure_ascii=False),
    )

    if len(merged):
        pub_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for keys, g in merged.groupby(
            ["model", "config", "task", "condition", "hop"], sort=True
        ):
            model, cfg, task, condition, hop = keys
            mean, lo, hi = _seed_ci(g["dispersion"].to_numpy(dtype=float))
            rows.append(
                {
                    "model": model,
                    "config": cfg,
                    "task": task,
                    "condition": condition,
                    "hop": int(hop),
                    "n_seeds": int(g["msg_id"].nunique()),
                    "mean": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
        summary = pd.DataFrame(rows)
        W.atomic_write_parquet(
            summary,
            pub_dir / "dispersion_trajectories_summary.parquet",
        )
        print(f"wrote {pub_dir / 'dispersion_trajectories_summary.parquet'}")
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute every cell")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-dialogue", action="store_true")
    ap.add_argument("--seeds-file", type=Path, default=None)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = ap.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")

    seeds_path = args.seeds_file or DEFAULT_SEEDS_FILE
    seeds_df = E.load_seed_manifest(seeds_path)
    exclude_dialogue = not args.include_dialogue
    keep = E.keep_seeds(seeds_df, exclude_dialogue)

    logs_root, derived_root, pub_dir = get_paths()
    if not logs_root.is_dir():
        print(f"no confirmatory logs under {logs_root}")
        return 0

    t0 = datetime.now(UTC)
    plan = E.build_plan(logs_root, derived_root, keep)
    if not plan:
        print(f"no accepted-seed chain logs under {logs_root}")
        return 0

    pending = {}
    for key, cell in sorted(plan.items()):
        current, reason = is_current(cell, exclude_dialogue=exclude_dialogue)
        if args.force or not current:
            pending[key] = cell
        status = (
            "current"
            if current and not args.force
            else (f"pending: {reason}" if not current else "pending: --force")
        )
        print(
            f"{cell['model']} / {cell['config']} / {cell['task']} / "
            f"{cell['condition']}: {len(cell['pairs'])} seed-chain pairs [{status}]"
        )

    print(f"\n{len(pending)} pending cell(s)")
    if args.dry_run:
        return 0

    if pending:
        model, device = load_embedder(args.device)
        print(f"embedding model loaded on {device}", flush=True)
        for key in sorted(pending):
            cell = pending[key]
            print(
                f"\nembedding trajectories {cell['model']} / {cell['config']} / "
                f"{cell['task']} / {cell['condition']} ...",
                flush=True,
            )
            df, accepted_sources, _ = compute_cell(
                cell, logs_root, model, device, args.batch_size
            )
            cell_dir = cell["cell_dir"]
            cell_dir.mkdir(parents=True, exist_ok=True)
            parquet_path = cell_dir / "dispersion_trajectories.parquet"
            meta_path = cell_dir / "dispersion_trajectories.meta.json"
            W.atomic_write_parquet(df, parquet_path)
            expected = E.expected_seeds_for_task(
                seeds_df, cell["task"], exclude_dialogue
            )
            W.atomic_write_text(
                meta_path,
                json.dumps(
                    {
                        "version": TRAJECTORY_VERSION,
                        "embedding_model": EMBEDDING_MODEL_NAME,
                        "device": device,
                        "dialogue_excluded": exclude_dialogue,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "model": cell["model"],
                        "config": cell["config"],
                        "task": cell["task"],
                        "condition": cell["condition"],
                        "n_seeds": int(df["msg_id"].nunique()) if len(df) else 0,
                        "n_rows": int(len(df)),
                        "expected": {
                            "seeds": expected,
                            "chains_per_seed": W.CHAINS_PER_SEED,
                            "hops": int(W.HOPS) + 1,
                        },
                        "candidates": E.cell_signature(cell),
                        "accepted_sources": accepted_sources,
                    },
                    indent=2,
                ),
            )
            print(
                f"  wrote {parquet_path} ({df['msg_id'].nunique()} seeds x "
                f"{df['hop'].nunique()} hops)",
                flush=True,
            )

    derived_root.mkdir(parents=True, exist_ok=True)
    merged = rebuild_exports(derived_root, pub_dir, seeds_df)
    elapsed = (datetime.now(UTC) - t0).total_seconds()
    print(f"\nmerged {len(merged)} seed-hop rows; elapsed {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())

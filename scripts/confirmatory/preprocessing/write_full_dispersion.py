#!/usr/bin/env python3
"""Preprocessing: confirmatory final-hop full-embedding dispersion (AN-01).

The confirmatory preprocessing projects final-hop texts onto the five semantic
axes but does not store the full embeddings. This script re-embeds the final-hop
text of every accepted chain (highest complete replicate per seed x chain,
dialogue seeds excluded by default) with ``all-mpnet-base-v2`` and computes,
for each seed, the mean pairwise cosine distance ``1 - cosine`` among its five
chains.

Outputs (per cell):

    full_dispersion.parquet
    full_dispersion.meta.json

under

    $DATA_DIR/data/confirmatory/derived/full_dispersion/<model>/<config>/<task>/<condition>/

plus a merged ``full_dispersion_all.parquet``, a ``coverage.json`` and the
seed-level contrast summary under
``$DATA_DIR/pub/confirmatory/full_dispersion/full_dispersion.json``.

The embeddings are normalized before taking cosine distances, and the texts are
embedded with the same model and 384-token limit used for the axis scores. The
analysis is exploratory and complements the preregistered H1 between-chain
variance.

Usage:
    python scripts/confirmatory/preprocessing/write_full_dispersion.py --dry-run
    python scripts/confirmatory/preprocessing/write_full_dispersion.py
    python scripts/confirmatory/preprocessing/write_full_dispersion.py --force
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

# Anchor the .env lookup at the repo root, as in write_stats_confirmatory.py.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"
DISPERSION_VERSION = "2"
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEEDS_FILE = W.default_seeds_file()

DISPERSION_COLUMNS = [
    "model",
    "config",
    "task",
    "condition",
    "msg_id",
    "n_chains",
    "n_pairs",
    "full_dispersion",
]


# ---------------------------------------------------------------------------
# Paths and manifests
# ---------------------------------------------------------------------------


def get_paths():
    from echochain.utils import get_data_dir

    data_dir = Path(get_data_dir())
    return (
        data_dir / "data" / "confirmatory" / "logs",
        data_dir / "data" / "confirmatory" / "derived" / "full_dispersion",
        data_dir / "pub" / "confirmatory" / "full_dispersion",
    )


# ---------------------------------------------------------------------------
# Cell bookkeeping
# ---------------------------------------------------------------------------


def is_current(cell: dict, *, exclude_dialogue: bool) -> tuple[bool, str]:
    parquet_path = cell["cell_dir"] / "full_dispersion.parquet"
    emb_path = cell["cell_dir"] / "full_embeddings.parquet"
    meta_path = cell["cell_dir"] / "full_dispersion.meta.json"
    if not parquet_path.exists() or not emb_path.exists() or not meta_path.exists():
        return False, "missing parquet, embeddings, or meta"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "unreadable meta"
    if meta.get("version") != DISPERSION_VERSION:
        return False, f"version {meta.get('version')} != {DISPERSION_VERSION}"
    if meta.get("embedding_model") != EMBEDDING_MODEL_NAME:
        return False, "embedding model changed"
    if bool(meta.get("dialogue_excluded")) != bool(exclude_dialogue):
        return False, "dialogue filter changed"
    if meta.get("candidates") != E.cell_signature(cell):
        return False, "source logs changed"
    return True, ""


# ---------------------------------------------------------------------------
# Model and scoring
# ---------------------------------------------------------------------------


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


def mean_pairwise_distance(vectors: np.ndarray) -> tuple[float, int]:
    """Mean pairwise cosine distance among the rows (normalized here)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    sim = unit @ unit.T
    n = unit.shape[0]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    distances = 1.0 - sim[mask]
    return float(distances.mean()), n * (n - 1) // 2


def compute_cell(
    cell: dict,
    logs_root: Path,
    model,
    device: str,
    batch_size: int,
):
    records, accepted_sources, skipped = E.select_accepted_records(cell, logs_root)
    for name, problem in skipped:
        print(f"  skip {name}: {problem}")

    if not records:
        return (
            pd.DataFrame(columns=DISPERSION_COLUMNS),
            pd.DataFrame(),
            accepted_sources,
            skipped,
        )

    texts = [rec["hop_text"] for rec in records]
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    emb = np.asarray(emb, dtype=np.float32)

    by_seed: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        by_seed.setdefault(rec["msg_id"], []).append(idx)

    rows = []
    for seed, indices in sorted(by_seed.items()):
        if len(indices) != W.CHAINS_PER_SEED:
            continue
        disp, n_pairs = mean_pairwise_distance(emb[indices])
        rows.append(
            {
                "model": cell["model"],
                "config": cell["config"],
                "task": cell["task"],
                "condition": cell["condition"],
                "msg_id": seed,
                "n_chains": len(indices),
                "n_pairs": n_pairs,
                "full_dispersion": disp,
            }
        )
    df = pd.DataFrame(rows, columns=DISPERSION_COLUMNS)
    if len(df):
        df = df.sort_values(["msg_id"]).reset_index(drop=True)

    emb_df = pd.DataFrame(
        emb, columns=[f"emb_{i:04d}" for i in range(emb.shape[1])]
    )
    emb_df.insert(0, "hop", int(W.HOPS))
    emb_df.insert(0, "rep", [rec["rep"] for rec in records])
    emb_df.insert(0, "chain", [rec["chain"] for rec in records])
    emb_df.insert(0, "msg_id", [rec["msg_id"] for rec in records])
    emb_df.insert(0, "condition", cell["condition"])
    emb_df.insert(0, "task", cell["task"])
    emb_df.insert(0, "config", cell["config"])
    emb_df.insert(0, "model", cell["model"])
    return df, emb_df, accepted_sources, skipped


# ---------------------------------------------------------------------------
# Global exports and summary
# ---------------------------------------------------------------------------


def _cell_key(model: str, config: str, task: str, condition: str) -> str:
    return f"{model}|{config}|{task}|{condition}"


def _mean_ci(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n > 1:
        half = float(t_dist.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
    else:
        half = float("nan")
    return {
        "mean": mean,
        "ci_lo": mean - half,
        "ci_hi": mean + half,
        "N": n,
        "n_seeds": n,
    }


def _paired_contrast(vs: pd.Series, ref: pd.Series) -> dict:
    eligible = vs.index.intersection(ref.index)
    diff = (vs.loc[eligible] - ref.loc[eligible]).dropna()
    n = len(diff)
    mean = float(diff.mean())
    if n > 1:
        half = float(t_dist.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n))
        from scipy.stats import ttest_rel

        p = float(ttest_rel(vs.loc[eligible], ref.loc[eligible]).pvalue)
    else:
        half = float("nan")
        p = float("nan")
    return {
        "contrast": mean,
        "ci_lo": mean - half,
        "ci_hi": mean + half,
        "p": p,
        "n_seeds": n,
    }


def write_summary(merged: pd.DataFrame, pub_dir: Path) -> dict:
    pub_dir.mkdir(parents=True, exist_ok=True)
    cells = {}
    for (model, config, task, condition), g in merged.groupby(
        ["model", "config", "task", "condition"]
    ):
        cells[_cell_key(model, config, task, condition)] = _mean_ci(
            g["full_dispersion"].to_numpy()
        )

    contrasts = []
    for (model, config, task), g in merged.groupby(["model", "config", "task"]):
        wide = g.pivot_table(
            index="msg_id", columns="condition", values="full_dispersion"
        )
        for reference in ("direct", "uniform_list"):
            if "vs_weighted" not in wide or reference not in wide:
                continue
            contrasts.append(
                {
                    "model": model,
                    "config": config,
                    "task": task,
                    "reference": reference,
                    **_paired_contrast(wide["vs_weighted"], wide[reference]),
                }
            )

    summary = {
        "meta": {
            "generated_at": datetime.now(UTC).isoformat(),
            "version": DISPERSION_VERSION,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "distance": "1 - cosine similarity (unit-normalized final-hop embeddings)",
            "estimator": "mean pairwise cosine distance among the five chains of a seed, then mean over seeds",
            "hop": int(W.HOPS),
            "dialogue_excluded": True,
            "status": "exploratory",
        },
        "cells": cells,
        "summary_counts": {
            reference: {
                "n_cells": int(sum(c["reference"] == reference for c in contrasts)),
                "positive_contrast": int(
                    sum(
                        c["reference"] == reference and c["contrast"] > 0
                        for c in contrasts
                    )
                ),
                "ci_excludes_zero": int(
                    sum(
                        c["reference"] == reference
                        and (c["ci_lo"] > 0 or c["ci_hi"] < 0)
                        for c in contrasts
                    )
                ),
            }
            for reference in ("direct", "uniform_list")
        },
        "contrasts": contrasts,
    }
    W.atomic_write_text(
        pub_dir / "full_dispersion.json",
        json.dumps(summary, indent=2, ensure_ascii=False),
    )
    return summary


def rebuild_global_export(derived_root: Path, pub_dir: Path, seeds_df: pd.DataFrame):
    cell_parquet_files = sorted(
        derived_root.glob("*/*/*/*/full_dispersion.parquet")
    )
    cell_meta_files = sorted(
        derived_root.glob("*/*/*/*/full_dispersion.meta.json")
    )
    if cell_parquet_files:
        merged = pd.concat(
            [pd.read_parquet(p) for p in cell_parquet_files], ignore_index=True
        )
        merged = merged.sort_values(
            ["model", "task", "condition", "msg_id"]
        ).reset_index(drop=True)
        W.atomic_write_parquet(merged, derived_root / "full_dispersion_all.parquet")
    else:
        merged = pd.DataFrame(columns=DISPERSION_COLUMNS)

    cells = []
    for meta_path in cell_meta_files:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        parquet_path = meta_path.with_name("full_dispersion.parquet")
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
                "generated_at": meta.get("generated_at"),
            }
        )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "version": DISPERSION_VERSION,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "n_cells": len(cells),
        "total_seeds": int(len(merged)),
        "cells": sorted(
            cells, key=lambda c: (c["model"], c["task"], c["condition"])
        ),
    }
    W.atomic_write_text(
        derived_root / "coverage.json",
        json.dumps(payload, indent=2, ensure_ascii=False),
    )
    if len(merged):
        write_summary(merged, pub_dir)
    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute every cell")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="list pending cells without loading models or writing anything",
    )
    ap.add_argument(
        "--include-dialogue",
        action="store_true",
        help="include dialogue seeds (excluded by default, matching the analysis)",
    )
    ap.add_argument(
        "--seeds-file",
        type=Path,
        default=None,
        help="seed manifest JSONL (default: confirmatory sampler manifest)",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="embedding device (default: CUDA if available, else CPU)",
    )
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
        n_pairs = sum(len(cands) for cands in cell["pairs"].values())
        status = (
            "current"
            if current and not args.force
            else (f"pending: {reason}" if not current else "pending: --force")
        )
        print(
            f"{cell['model']} / {cell['config']} / {cell['task']} / "
            f"{cell['condition']}: {n_pairs} seed-chain pairs [{status}]"
        )

    print(
        f"\n{len(pending)} pending cell(s), "
        f"{sum(sum(len(v) for v in c['pairs'].values()) for c in pending.values())} "
        "accepted-chain candidate(s)"
    )
    if args.dry_run:
        return 0

    if pending:
        model, device = load_embedder(args.device)
        print(f"embedding model loaded on {device}")

        for key in sorted(pending):
            cell = pending[key]
            print(
                f"\nembedding {cell['model']} / {cell['config']} / "
                f"{cell['task']} / {cell['condition']} ...",
                flush=True,
            )
            df, emb_df, accepted_sources, _ = compute_cell(
                cell, logs_root, model, device, args.batch_size
            )
            cell_dir = cell["cell_dir"]
            cell_dir.mkdir(parents=True, exist_ok=True)
            parquet_path = cell_dir / "full_dispersion.parquet"
            emb_path = cell_dir / "full_embeddings.parquet"
            meta_path = cell_dir / "full_dispersion.meta.json"
            W.atomic_write_parquet(df, parquet_path)
            W.atomic_write_parquet(emb_df, emb_path)
            expected = E.expected_seeds_for_task(
                seeds_df, cell["task"], exclude_dialogue
            )
            W.atomic_write_text(
                meta_path,
                json.dumps(
                    {
                        "version": DISPERSION_VERSION,
                        "embedding_model": EMBEDDING_MODEL_NAME,
                        "device": device,
                        "dialogue_excluded": exclude_dialogue,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "model": cell["model"],
                        "config": cell["config"],
                        "task": cell["task"],
                        "condition": cell["condition"],
                        "n_seeds": int(df["msg_id"].nunique()) if len(df) else 0,
                        "n_chains": int(df["n_chains"].sum()) if len(df) else 0,
                        "embedding_dimensions": int(emb_df.shape[1] - 8) if len(emb_df) else 0,
                        "embeddings_file": "full_embeddings.parquet",
                        "expected": {
                            "seeds": expected,
                            "chains_per_seed": W.CHAINS_PER_SEED,
                        },
                        "candidates": E.cell_signature(cell),
                        "accepted_sources": accepted_sources,
                    },
                    indent=2,
                ),
            )
            print(f"  wrote {parquet_path} ({len(df)} seeds)")

    derived_root.mkdir(parents=True, exist_ok=True)
    merged = rebuild_global_export(derived_root, pub_dir, seeds_df)
    elapsed = (datetime.now(UTC) - t0).total_seconds()
    print(f"\nmerged {len(merged)} seed rows; total elapsed {elapsed / 60:.1f} min")
    print(f"derived root: {derived_root}")
    print(f"summary: {pub_dir / 'full_dispersion.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Preprocessing: per-seed trajectories for the examples figure only.

The examples figure (Results, replacing the examples table) shows three concrete
seed texts (diversity, fidelity, drift cases). To plot the trajectory of the same
seed whose text is shown, this script computes the two per-seed measures that
are not stored per seed elsewhere:

* cosine similarity to the seed at every hop, averaged over the five chains;
* semantic-axis scores on the abstract-to-concrete and factual-to-narrative
  axes at every hop, averaged over the five chains.

Between-chain dispersion over hops is already stored per seed in
``dispersion_trajectories_all.parquet`` and is not recomputed here.

The three example cases are selected exactly as in
``analysis_03_results_assets.ipynb`` (largest H1 contrast, most negative H2
cosine contrast, most negative H3-factual contrast -> model, task, seed).
For each hypothesis the script also selects the top-k example seeds (default 3)
for the appendix version of the examples figure: rank 1 is the seed used in the
main figure.

Outputs (under ``$DATA_DIR/data/confirmatory/derived/examples_figure/``):

    examples_figure_seed_trajectories.parquet
    examples_figure_seed_trajectories.meta.json
    examples_figure_cases.json
    examples_figure_cases_top3.json

Usage:
    python scripts/confirmatory/preprocessing/write_examples_figure_seed_trajectories.py --dry-run
    python scripts/confirmatory/preprocessing/write_examples_figure_seed_trajectories.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import write_dispersion_trajectories as D  # noqa: E402
import write_entailment_rates as E  # noqa: E402
import write_stats_confirmatory as W  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"
AXES_TO_COMPUTE = ("abstract_to_concrete", "factual_to_narrative")
SCRIPT_VERSION = "1"
DEFAULT_BATCH_SIZE = 128

TRAJECTORY_COLUMNS = [
    "model",
    "config",
    "task",
    "condition",
    "msg_id",
    "hop",
    "n_chains",
    "cosine_to_seed",
    "axis_abstract_to_concrete",
    "axis_factual_to_narrative",
]


def get_paths():
    from echochain.utils import get_data_dir

    data_dir = Path(get_data_dir())
    return (
        data_dir / "data" / "confirmatory" / "logs",
        data_dir / "data" / "confirmatory" / "derived" / "examples_figure",
        data_dir / "pub" / "confirmatory" / "hypothesis_tests",
    )


def select_example_cases(hyp_pub: Path, top_k: int = 3) -> list[dict]:
    """Select the top-k example seeds per hypothesis (rank 1 = analysis_03 cell 27)."""
    ht = json.loads((hyp_pub / "hypothesis_tests.json").read_text(encoding="utf-8"))
    pe = pd.read_parquet(hyp_pub / "per_seed_estimands.parquet")
    rows = [
        {"model": model, **t}
        for model, block in ht["models"].items()
        for t in block["tests"]
    ]
    tests = pd.DataFrame(rows)

    def seed_values(model: str, task: str, estimand: str) -> pd.DataFrame:
        sub = pe[
            (pe["model"] == model)
            & (pe["task"] == task)
            & (pe["estimand"] == estimand)
        ]
        return sub.pivot_table(index="msg_id", columns="condition", values="value")

    def config_for(model: str, task: str) -> str:
        sub = pe[(pe["model"] == model) & (pe["task"] == task)]
        return str(sub["config"].iloc[0])

    h1 = tests[tests["hypothesis"] == "H1"].sort_values(
        "contrast", ascending=False
    ).iloc[0]
    div_model, div_task = h1["model"], h1["task"]
    div_p = seed_values(div_model, div_task, "full_dispersion")
    div_seeds = (
        (div_p["vs_weighted"] - div_p["direct"])
        .sort_values(ascending=False)
        .index[:top_k]
        .tolist()
    )

    h2 = tests[
        (tests["hypothesis"] == "H2") & (tests["metric"] == "cosine")
    ].sort_values("contrast").iloc[0]
    fid_model, fid_task = h2["model"], h2["task"]
    fid_p = seed_values(fid_model, fid_task, "cosine")
    fid_seeds = (
        (fid_p["vs_weighted"] - fid_p["direct"])
        .sort_values(ascending=True)
        .index[:top_k]
        .tolist()
    )

    h3 = tests[
        (tests["hypothesis"] == "H3-factual")
        & (tests["metric"] == "factual_to_narrative")
    ].sort_values("contrast").iloc[0]
    drift_model, drift_task = h3["model"], h3["task"]
    drift_p = seed_values(drift_model, drift_task, "slope_factual_to_narrative")
    drift_seeds = (
        drift_p["vs_weighted"].sort_values(ascending=True).index[:top_k].tolist()
    )

    return [
        {
            "case": "Diversity",
            "model": str(div_model),
            "config": config_for(div_model, div_task),
            "task": str(div_task),
            "seeds": [str(x) for x in div_seeds],
            "selection_estimand": "full_dispersion",
        },
        {
            "case": "Fidelity",
            "model": str(fid_model),
            "config": config_for(fid_model, fid_task),
            "task": str(fid_task),
            "seeds": [str(x) for x in fid_seeds],
            "selection_estimand": "cosine",
        },
        {
            "case": "Drift",
            "model": str(drift_model),
            "config": config_for(drift_model, drift_task),
            "task": str(drift_task),
            "seeds": [str(x) for x in drift_seeds],
            "selection_estimand": "slope_factual_to_narrative",
        },
    ]


def compute_seed(
    cell: dict,
    seed: str,
    logs_root: Path,
    model,
    batch_size: int,
):
    from echochain.semantic_axes import AXES, project_onto_axis

    cell_seed = {
        **cell,
        "pairs": {k: v for k, v in cell["pairs"].items() if k[0] == seed},
    }
    records, accepted_sources, skipped = D.select_accepted_chains(cell_seed, logs_root)
    for name, problem in skipped:
        print(f"  skip {name}: {problem}")
    recs = sorted(records, key=lambda r: r["chain"])
    if len(recs) != W.CHAINS_PER_SEED:
        raise RuntimeError(
            f"{cell['model']} / {cell['task']} / {cell['condition']} / {seed}: "
            f"expected {W.CHAINS_PER_SEED} chains, got {len(recs)}"
        )

    n_hops = int(W.HOPS) + 1
    texts = [text for rec in recs for text in rec["texts"]]
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    emb = np.asarray(emb, dtype=np.float32).reshape(len(recs), n_hops, -1)

    # Cosine similarity to the seed (hop 0), averaged over the five chains.
    norms = np.linalg.norm(emb, axis=2, keepdims=True)
    unit = emb / np.clip(norms, 1e-12, None)
    seed_vec = unit[0, 0]
    cosine = np.einsum("ihd,d->ih", unit, seed_vec).mean(axis=0)

    # Semantic-axis scores, averaged over the five chains.
    axis_scores = {}
    for axis in AXES_TO_COMPUTE:
        start_vec, end_vec = AXES[axis]
        scores = np.empty((len(recs), n_hops), dtype=float)
        for i in range(len(recs)):
            for h in range(n_hops):
                scores[i, h] = float(
                    project_onto_axis(emb[i, h], start_vec, end_vec)
                )
        axis_scores[axis] = scores.mean(axis=0)

    rows = []
    for hop in range(n_hops):
        rows.append(
            {
                "model": cell["model"],
                "config": cell["config"],
                "task": cell["task"],
                "condition": cell["condition"],
                "msg_id": seed,
                "hop": hop,
                "n_chains": len(recs),
                "cosine_to_seed": float(cosine[hop]),
                "axis_abstract_to_concrete": float(
                    axis_scores["abstract_to_concrete"][hop]
                ),
                "axis_factual_to_narrative": float(
                    axis_scores["factual_to_narrative"][hop]
                ),
            }
        )
    df = pd.DataFrame(rows, columns=TRAJECTORY_COLUMNS)
    return df, accepted_sources, skipped, recs[0]["texts"][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seeds-file", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")

    logs_root, derived_root, hyp_pub = get_paths()
    if not logs_root.is_dir():
        print(f"no confirmatory logs under {logs_root}")
        return 0

    seeds_path = args.seeds_file or W.default_seeds_file()
    seeds_df = E.load_seed_manifest(seeds_path)
    exclude_dialogue = True
    keep = E.keep_seeds(seeds_df, exclude_dialogue)

    cases = select_example_cases(hyp_pub, top_k=args.top_k)
    for case in cases:
        print(
            f"{case['case']}: {case['model']} / {case['task']} / "
            f"seeds {case['seeds']}"
        )

    plan = E.build_plan(logs_root, derived_root, keep)
    cells_by_case = {}
    for case in cases:
        cells = [
            cell
            for _key, cell in sorted(plan.items())
            if cell["model"] == case["model"]
            and cell["task"] == case["task"]
            and cell["config"] == case["config"]
        ]
        cells_by_case[case["case"]] = cells
        for cell in cells:
            print(
                f"  {case['case']} | {cell['model']} / {cell['config']} / "
                f"{cell['task']} / {cell['condition']}: "
                f"{len(case['seeds'])} seed(s)"
            )
        if len(cells) != 3:
            print(
                f"warning: expected 3 condition cells for {case['case']}, "
                f"found {len(cells)}"
            )

    jobs = [
        (case, rank, seed, cell)
        for case in cases
        for rank, seed in enumerate(case["seeds"], start=1)
        for cell in cells_by_case[case["case"]]
    ]
    print(f"\n{len(jobs)} seed-condition job(s)")

    if args.dry_run:
        return 0

    if not jobs:
        print("no example cells found")
        return 0

    model, device = D.load_embedder(args.device)
    print(f"embedding model loaded on {device}", flush=True)
    t0 = datetime.now(UTC)

    frames = []
    accepted_by_cell = {}
    seed_texts = {}
    for (case, rank, seed, cell) in jobs:
        print(
            f"computing {case['case']} rank {rank} ({seed}) for {cell['model']} / "
            f"{cell['task']} / {cell['condition']} ...",
            flush=True,
        )
        df, accepted_sources, _skipped, seed_text = compute_seed(
            cell, seed, logs_root, model, args.batch_size
        )
        frames.append(df)
        accepted_by_cell[
            f"{cell['model']}|{cell['config']}|{cell['task']}|{cell['condition']}|{seed}"
        ] = accepted_sources
        seed_texts[(case["case"], seed)] = seed_text

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(
        ["model", "task", "condition", "msg_id", "hop"]
    ).reset_index(drop=True)
    merged = merged[TRAJECTORY_COLUMNS]

    derived_root.mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(
        merged, derived_root / "examples_figure_seed_trajectories.parquet"
    )

    cases_top1 = []
    for case in cases:
        first = case["seeds"][0]
        cases_top1.append(
            {
                "case": case["case"],
                "model": case["model"],
                "config": case["config"],
                "task": case["task"],
                "seed": first,
                "selection_estimand": case["selection_estimand"],
                "seed_text": seed_texts.get((case["case"], first)),
            }
        )
    W.atomic_write_text(
        derived_root / "examples_figure_cases.json",
        json.dumps(cases_top1, indent=2, ensure_ascii=False),
    )

    cases_topk = []
    for case in cases:
        cases_topk.append(
            {
                "case": case["case"],
                "model": case["model"],
                "config": case["config"],
                "task": case["task"],
                "selection_estimand": case["selection_estimand"],
                "examples": [
                    {
                        "rank": i,
                        "seed": seed,
                        "seed_text": seed_texts.get((case["case"], seed)),
                    }
                    for i, seed in enumerate(case["seeds"], start=1)
                ],
            }
        )
    W.atomic_write_text(
        derived_root / f"examples_figure_cases_top{args.top_k}.json",
        json.dumps(cases_topk, indent=2, ensure_ascii=False),
    )

    # Sanity check: hop-200 cosine should match the stored per-seed estimand.
    pe = pd.read_parquet(hyp_pub / "per_seed_estimands.parquet")
    last = merged[merged["hop"] == int(W.HOPS)]
    diffs = []
    for _, row in last.iterrows():
        sub = pe[
            (pe["model"] == row["model"])
            & (pe["task"] == row["task"])
            & (pe["condition"] == row["condition"])
            & (pe["msg_id"] == row["msg_id"])
            & (pe["estimand"] == "cosine")
        ]
        if len(sub):
            diffs.append(abs(float(row["cosine_to_seed"]) - float(sub["value"].iloc[0])))
    max_diff = float(max(diffs)) if diffs else float("nan")
    print(f"max |hop-200 cosine - per-seed estimand| = {max_diff:.3e}")

    W.atomic_write_text(
        derived_root / "examples_figure_seed_trajectories.meta.json",
        json.dumps(
            {
                "version": SCRIPT_VERSION,
                "purpose": "examples figure only (main and top-k seeds per hypothesis)",
                "embedding_model": EMBEDDING_MODEL_NAME,
                "device": device,
                "dialogue_excluded": exclude_dialogue,
                "generated_at": datetime.now(UTC).isoformat(),
                "axes": list(AXES_TO_COMPUTE),
                "cases": cases_topk,
                "n_cells": len({
                    (cell["model"], cell["config"], cell["task"], cell["condition"])
                    for cells in cells_by_case.values()
                    for cell in cells
                }),
                "n_jobs": len(jobs),
                "n_rows": int(len(merged)),
                "max_abs_hop200_cosine_diff": max_diff,
                "accepted_sources": accepted_by_cell,
            },
            indent=2,
        ),
    )
    elapsed = (datetime.now(UTC) - t0).total_seconds()
    print(
        f"wrote {derived_root / 'examples_figure_seed_trajectories.parquet'} "
        f"({len(merged)} rows); elapsed {elapsed / 60:.1f} min"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

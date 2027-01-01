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
    examples_figure_chain_pc1.parquet

The ``examples_figure_chain_pc1.parquet`` file stores, for the five chains of
each example seed, the per-hop projection onto the first principal component of
the full ``all-mpnet-base-v2`` embedding space. PC1 is fit per example seed on
the pooled chains (5) and hops (0..200) of the two H1 plotted conditions
(``direct`` and ``vs_weighted``); the projection is then written for every
condition. The component is centered so the hop-0 projection is zero (all five
chains share the seed at hop 0) and sign-flipped so the ``vs_weighted``
hop-200 mean is positive. These trajectories feed the H1 panel of the
"Option B2" examples figure, where the five-chain fan-out visualizes the same
between-chain dispersion that H1 measures.

Usage:
    python scripts/confirmatory/preprocessing/write_examples_figure_seed_trajectories.py --dry-run
    python scripts/confirmatory/preprocessing/write_examples_figure_seed_trajectories.py --device cuda
"""

from __future__ import annotations

import argparse
import copy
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
SCRIPT_VERSION = "2"
DEFAULT_BATCH_SIZE = 128

# Allowed tasks/models for example selection. Overridden by
# examples_figure_sampling_config.json in the derived examples_figure directory
# when present (the notebook writes this file from its EXAMPLE_TASKS and
# EXAMPLE_MODELS constants).
EXAMPLE_TASKS = ["paraphrase", "improve"]
EXAMPLE_MODELS = [
    "Llama-3.1-8B",
    "Qwen3-32B",
    "gemma-4-31b-it",
    "gpt-6-luna",
]

# Conditions whose chains/hops are pooled to fit the per-seed PC1 used in the
# examples-figure H1 panel (the two plotted conditions for H1). The projection
# is still written for every condition so the data are complete.
PC1_FIT_CONDITIONS = ("direct", "vs_weighted")

CHAIN_PC1_COLUMNS = [
    "model",
    "config",
    "task",
    "condition",
    "msg_id",
    "chain",
    "hop",
    "pc1",
]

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


def load_sampling_config(derived_root: Path):
    cfg_path = derived_root / "examples_figure_sampling_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return (
            list(cfg.get("tasks", EXAMPLE_TASKS)),
            list(cfg.get("models", EXAMPLE_MODELS)),
        )
    return list(EXAMPLE_TASKS), list(EXAMPLE_MODELS)


def select_example_cases(
    hyp_pub: Path, top_k: int = 3, tasks=None, models=None
) -> list[dict]:
    """Select the top-k example seeds per hypothesis (rank 1 = analysis_03 cell 27)."""
    ht = json.loads((hyp_pub / "hypothesis_tests.json").read_text(encoding="utf-8"))
    pe = pd.read_parquet(hyp_pub / "per_seed_estimands.parquet")
    rows = [
        {"model": model, **t}
        for model, block in ht["models"].items()
        for t in block["tests"]
    ]
    tests = pd.DataFrame(rows)
    if tasks is not None:
        tests = tests[tests["task"].isin(tasks)]
    if models is not None:
        tests = tests[tests["model"].isin(models)]
    if tests.empty:
        raise ValueError(
            f"no hypothesis tests match tasks={tasks} models={models}"
        )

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


def select_diversity_seeds_constrained(
    hyp_pub: Path,
    model: str,
    task: str,
    top_k: int = 3,
    quantile: float = 0.75,
):
    """Diversity seeds with high dispersion contrast and high fidelity.

    Ranks seeds by the full_dispersion VS-minus-direct contrast but keeps only
    seeds whose VS cosine similarity to the seed is at or above the within-cell
    ``quantile``. If fewer than ``top_k`` seeds qualify, lowers the quantile
    (0.75 -> 0.5 -> 0.25 -> 0.0) until enough are available.
    """
    pe = pd.read_parquet(hyp_pub / "per_seed_estimands.parquet")

    def seed_values(estimand: str) -> pd.DataFrame:
        sub = pe[
            (pe["model"] == model)
            & (pe["task"] == task)
            & (pe["estimand"] == estimand)
        ]
        return sub.pivot_table(index="msg_id", columns="condition", values="value")

    disp = seed_values("full_dispersion")
    target = (disp["vs_weighted"] - disp["direct"]).sort_values(ascending=False)
    fid_vs = seed_values("cosine")["vs_weighted"].reindex(target.index)

    used_quantile = 0.0
    threshold = float(fid_vs.min())
    seeds: list[str] = []
    for q in (quantile, 0.5, 0.25, 0.0):
        used_quantile = q
        threshold = float(fid_vs.quantile(q))
        eligible = fid_vs >= threshold
        seeds = target[eligible].index[:top_k].tolist()
        if len(seeds) >= top_k:
            break
    return [str(x) for x in seeds], used_quantile, threshold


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
    chains = [int(r["chain"]) for r in recs]
    return df, accepted_sources, skipped, recs[0]["texts"][0], emb, chains


def _build_chain_pc1(
    emb_by_seed: dict[tuple[str, str, str], tuple[np.ndarray, list[int]]],
    cases: list[dict],
) -> tuple[list[dict], dict[tuple[str, str], float]]:
    """Per-chain PC1 trajectories for the examples-figure H1 panel.

    For each example seed, PC1 is fit on the pooled embeddings of the five
    chains and all hops (0..200) of the two H1 plotted conditions
    (``direct`` and ``vs_weighted``). Every condition's chains are then
    projected onto that component. The component is centered so the hop-0
    projection is zero and sign-flipped so the ``vs_weighted`` hop-200 mean is
    positive.

    Returns (rows, var_explained) where rows is a list of long-format dicts
    with one entry per chain, hop, and condition, and var_explained maps
    (case_name, seed) -> fraction of variance captured by PC1.
    """
    from sklearn.decomposition import PCA

    # Map (case_name, seed) -> (model, config, task) for row writing.
    case_meta: dict[tuple[str, str], dict] = {}
    for case in cases:
        for seed in case["seeds"]:
            case_meta[(case["case"], seed)] = {
                "model": case["model"],
                "config": case["config"],
                "task": case["task"],
            }

    rows: list[dict] = []
    var_explained: dict[tuple[str, str], float] = {}
    # Group conditions by (case_name, seed).
    grouped: dict[tuple[str, str], dict[str, tuple[np.ndarray, list[int]]]] = {}
    for (case_name, seed, condition), payload in emb_by_seed.items():
        grouped.setdefault((case_name, seed), {})[condition] = payload

    for (case_name, seed), by_cond in sorted(grouped.items()):
        meta = case_meta.get((case_name, seed))
        if meta is None:
            print(f"  skip PC1 for {case_name}/{seed}: no case meta")
            continue
        # Pool embeddings across the H1 plotted conditions.
        pool = []
        for cond in PC1_FIT_CONDITIONS:
            if cond not in by_cond:
                print(
                    f"  skip PC1 for {case_name}/{seed}: missing condition {cond}"
                )
                pool = None
                break
            emb, _ = by_cond[cond]
            n_chains, n_hops, _ = emb.shape
            pool.append(emb.reshape(n_chains * n_hops, -1))
        if not pool:
            continue
        pooled = np.concatenate(pool, axis=0)

        pca = PCA(n_components=1, svd_solver="full")
        pca.fit(pooled)
        comp = pca.components_[0]  # (n_dim,)
        var_explained[(case_name, seed)] = float(pca.explained_variance_ratio_[0])

        # Center so hop-0 projection is zero. At hop 0 all five chains share the
        # seed text, so every hop-0 embedding is identical; project that vector
        # and subtract.
        any_emb = next(iter(by_cond.values()))[0]
        hop0_center = float(any_emb[0, 0] @ comp)

        # Project every condition's chains; flip sign so the vs_weighted
        # hop-200 mean is positive.
        proj_by_cond: dict[str, np.ndarray] = {}
        for cond, (emb, chains) in by_cond.items():
            proj = emb @ comp  # (n_chains, n_hops)
            proj = proj - hop0_center
            proj_by_cond[cond] = (proj, chains)

        vs_proj, _ = proj_by_cond.get("vs_weighted", (np.empty(0), []))
        if vs_proj.size and float(vs_proj[:, -1].mean()) < 0:
            for cond in proj_by_cond:
                proj, chains = proj_by_cond[cond]
                proj_by_cond[cond] = (-proj, chains)

        for cond, (proj, chains) in proj_by_cond.items():
            n_chains, n_hops = proj.shape
            for ci, cid in enumerate(chains):
                for hop in range(n_hops):
                    rows.append(
                        {
                            "model": meta["model"],
                            "config": meta["config"],
                            "task": meta["task"],
                            "condition": cond,
                            "msg_id": seed,
                            "chain": int(cid),
                            "hop": int(hop),
                            "pc1": float(proj[ci, hop]),
                        }
                    )
    return rows, var_explained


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

    tasks, models = load_sampling_config(derived_root)
    print(f"example sampling tasks: {tasks}")
    print(f"example sampling models: {models}")
    cases = select_example_cases(
        hyp_pub, top_k=args.top_k, tasks=tasks, models=models
    )
    cases_constrained = copy.deepcopy(cases)
    div_constrained = next(c for c in cases_constrained if c["case"] == "Diversity")
    constrained_seeds, used_quantile, threshold = select_diversity_seeds_constrained(
        hyp_pub,
        div_constrained["model"],
        div_constrained["task"],
        top_k=args.top_k,
    )
    div_constrained["seeds"] = constrained_seeds
    div_constrained["selection"] = "constrain_fidelity"
    div_constrained["constraint_estimand"] = "cosine"
    div_constrained["constraint_quantile"] = used_quantile
    div_constrained["constraint_threshold"] = threshold
    for case in cases:
        print(
            f"{case['case']}: {case['model']} / {case['task']} / "
            f"seeds {case['seeds']}"
        )
    print(
        f"Diversity (constrain_fidelity, q={used_quantile}, "
        f"cosine_vs>={threshold:.3f}): {div_constrained['model']} / "
        f"{div_constrained['task']} / seeds {div_constrained['seeds']}"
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

    union_seeds = {case["case"]: list(case["seeds"]) for case in cases}
    for case in cases_constrained:
        for seed in case["seeds"]:
            if seed not in union_seeds[case["case"]]:
                union_seeds[case["case"]].append(seed)
    compute_cases = [
        {**case, "seeds": union_seeds[case["case"]]} for case in cases
    ]
    jobs = [
        (case, rank, seed, cell)
        for case in compute_cases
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
    # Per (case, seed, condition): (emb array shape (n_chains, n_hops, n_dim),
    # chain ids). Collected so PC1 can be fit per example seed on the pooled
    # chains/hops of the two H1 plotted conditions.
    emb_by_seed: dict[tuple[str, str, str], tuple[np.ndarray, list[int]]] = {}
    for (case, rank, seed, cell) in jobs:
        print(
            f"computing {case['case']} rank {rank} ({seed}) for {cell['model']} / "
            f"{cell['task']} / {cell['condition']} ...",
            flush=True,
        )
        df, accepted_sources, _skipped, seed_text, emb, chains = compute_seed(
            cell, seed, logs_root, model, args.batch_size
        )
        frames.append(df)
        accepted_by_cell[
            f"{cell['model']}|{cell['config']}|{cell['task']}|{cell['condition']}|{seed}"
        ] = accepted_sources
        seed_texts[(case["case"], seed)] = seed_text
        emb_by_seed[(case["case"], seed, cell["condition"])] = (emb, chains)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(
        ["model", "task", "condition", "msg_id", "hop"]
    ).reset_index(drop=True)
    merged = merged[TRAJECTORY_COLUMNS]

    derived_root.mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(
        merged, derived_root / "examples_figure_seed_trajectories.parquet"
    )

    # Per-chain PC1 trajectories for the examples-figure H1 panel.
    chain_pc1_rows, pc1_var_by_seed = _build_chain_pc1(emb_by_seed, compute_cases)
    if chain_pc1_rows:
        chain_pc1_df = pd.DataFrame(chain_pc1_rows, columns=CHAIN_PC1_COLUMNS)
        chain_pc1_df = chain_pc1_df.sort_values(
            ["model", "task", "condition", "msg_id", "chain", "hop"]
        ).reset_index(drop=True)
        W.atomic_write_parquet(
            chain_pc1_df, derived_root / "examples_figure_chain_pc1.parquet"
        )
        print(
            f"wrote {derived_root / 'examples_figure_chain_pc1.parquet'} "
            f"({len(chain_pc1_df)} rows; PC1 variance explained per seed: "
            + ", ".join(f"{k}={v:.3f}" for k, v in pc1_var_by_seed.items())
            + ")"
        )
    else:
        print("warning: no per-chain PC1 rows written (emb_by_seed empty)")

    def write_cases_files(case_list, suffix: str):
        cases_top1 = []
        for case in case_list:
            first = case["seeds"][0]
            entry = {
                "case": case["case"],
                "model": case["model"],
                "config": case["config"],
                "task": case["task"],
                "seed": first,
                "selection_estimand": case["selection_estimand"],
                "seed_text": seed_texts.get((case["case"], first)),
            }
            for key in (
                "selection",
                "constraint_estimand",
                "constraint_quantile",
                "constraint_threshold",
            ):
                if key in case:
                    entry[key] = case[key]
            cases_top1.append(entry)
        W.atomic_write_text(
            derived_root / f"examples_figure_cases{suffix}.json",
            json.dumps(cases_top1, indent=2, ensure_ascii=False),
        )
        cases_topk = []
        for case in case_list:
            entry = {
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
            for key in (
                "selection",
                "constraint_estimand",
                "constraint_quantile",
                "constraint_threshold",
            ):
                if key in case:
                    entry[key] = case[key]
            cases_topk.append(entry)
        W.atomic_write_text(
            derived_root / f"examples_figure_cases_top{args.top_k}{suffix}.json",
            json.dumps(cases_topk, indent=2, ensure_ascii=False),
        )
        return cases_topk

    cases_topk = write_cases_files(cases, "")
    cases_constrained_topk = write_cases_files(cases_constrained, "_constrained")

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
                "cases_constrained": cases_constrained_topk,
                "chain_pc1": {
                    "path": "examples_figure_chain_pc1.parquet",
                    "fit_conditions": list(PC1_FIT_CONDITIONS),
                    "centering": "hop-0 mean subtracted",
                    "sign": "flipped so vs_weighted hop-200 mean is positive",
                    "var_explained": {
                        f"{case}|{seed}": var
                        for (case, seed), var in pc1_var_by_seed.items()
                    },
                },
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

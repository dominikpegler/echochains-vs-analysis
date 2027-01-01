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
Four extra cases cover the remaining outcome measures: H2 seed-to-hop and
hop-to-seed entailment rates, H3-abstract drift, and the H4 entailment-rate
asymmetry. Their per-hop rates are read from the stored all-hops entailment
rate trajectories (no new scoring). For each hypothesis the script also
selects the top-k example seeds (default 3) for the appendix version of the
examples figure: rank 1 is the seed used in the main figure. The extra cases
are also written to separate ``*_extra*.json`` files so the existing figures
keep their case lists.

Outputs (under ``$DATA_DIR/data/confirmatory/derived/examples_figure/``):

    examples_figure_seed_trajectories.parquet
    examples_figure_seed_trajectories.meta.json
    examples_figure_cases.json
    examples_figure_cases_top3.json
    examples_figure_cases_extra.json
    examples_figure_cases_extra_top3.json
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
    "entail_ab_rate",
    "entail_ba_rate",
    "entail_asymmetry_rate",
]

# Cases whose per-hop trajectories come from the stored entailment-rate
# trajectories and need no embeddings.
RATE_CASES = ("Fidelity seed-to-hop", "Fidelity hop-to-seed", "Asymmetry")
EXTRA_CASES = (
    "Fidelity seed-to-hop",
    "Fidelity hop-to-seed",
    "Drift (abstract)",
    "Asymmetry",
)

# The two H3 drift examples use a 25-word limit; the other cases use
# ``max_words`` (22).
DRIFT_CASES = ("Drift (factual)", "Drift (abstract)")
DRIFT_MAX_WORDS = 25

# Seeds excluded from an example case by the author (case name, seed).
# Drift: VS_S_NWS_005 is blacklisted; VS_S_SPH_014 is skipped because it is
# the Asymmetry example of the same 2x2 figure, and VS_S_FIC_018 because its
# seed text is already shown in the H2 seed-to-hop panel of that figure.
BLACKLIST = {
    ("Asymmetry", "VS_S_ENC_005"),
    ("Drift (factual)", "VS_S_NWS_005"),
    ("Drift (factual)", "VS_S_SPH_014"),
    ("Drift (factual)", "VS_S_FIC_018"),
}


def get_paths():
    from echochain.utils import get_data_dir

    data_dir = Path(get_data_dir())
    return (
        data_dir / "data" / "confirmatory" / "logs",
        data_dir / "data" / "confirmatory" / "derived" / "examples_figure",
        data_dir / "pub" / "confirmatory" / "hypothesis_tests",
    )


def rates_trajectories_path() -> Path:
    from echochain.utils import get_data_dir

    return (
        Path(get_data_dir())
        / "data"
        / "confirmatory"
        / "derived"
        / "entailment_rate_trajectories"
        / "entailment_rate_trajectories_all.parquet"
    )


def load_sampling_config(derived_root: Path):
    cfg_path = derived_root / "examples_figure_sampling_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return (
            list(cfg.get("tasks", EXAMPLE_TASKS)),
            list(cfg.get("models", EXAMPLE_MODELS)),
            int(cfg.get("max_words", 22)),
        )
    return list(EXAMPLE_TASKS), list(EXAMPLE_MODELS), 22


def select_example_cases(
    hyp_pub: Path,
    top_k: int = 3,
    tasks=None,
    models=None,
    logs_root: Path | None = None,
    max_words: int = 22,
) -> list[dict]:
    """Select the top-k example seeds per hypothesis (rank 1 = analysis_03 cell 27).

    The four extra cases keep only seeds whose displayed texts (seed text and
    the hop-200 text under direct prompting and VS) have at most ``max_words``
    words, so the figure needs no truncation.
    """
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

    def eligible(
        model: str,
        task: str,
        seed: str,
        diversity: bool = False,
        case: str | None = None,
    ) -> bool:
        """Check that every text shown for the seed fits the word limit.

        Non-diversity examples show the seed text and one hop-200 text per
        condition. The diversity example shows the seed text and the five
        hop-200 chain texts per condition, so all ten are checked.
        """
        if logs_root is None:
            return True
        limit = DRIFT_MAX_WORDS if case in DRIFT_CASES else max_words
        chains = range(1, 6) if diversity else (1,)
        texts = []
        for condition in ("direct", "vs_weighted"):
            d = logs_root / model / "confirmatory" / task / condition
            for chain in chains:
                paths = sorted(d.glob(f"MSG_{seed}_chain_{chain:03d}*.json"))
                if not paths:
                    return False
                complete = [
                    p
                    for p in paths
                    if len(json.loads(p.read_text(encoding="utf-8"))) >= 201
                ]
                data = json.loads(
                    (complete or paths)[-1].read_text(encoding="utf-8")
                )
                if not data:
                    return False
                texts.append(data[0]["text"])
                texts.append(data[-1]["text"])
        return max(len(str(t).split()) for t in texts) <= limit

    def take_eligible(
        ordered_seeds,
        model: str,
        task: str,
        diversity: bool = False,
        n: int | None = None,
        case: str | None = None,
    ) -> list[str]:
        n = top_k if n is None else n
        out = []
        for seed in ordered_seeds:
            seed = str(seed)
            if case is not None and (case, seed) in BLACKLIST:
                continue
            if eligible(model, task, seed, diversity=diversity, case=case):
                out.append(seed)
            if len(out) >= n:
                break
        return out

    def pick_cell(
        tests_sorted, order_fn, diversity: bool = False, case: str | None = None
    ):
        """First cell (in contrast order) with top_k eligible seeds."""
        for _, row in tests_sorted.iterrows():
            model, task = str(row["model"]), str(row["task"])
            seeds = take_eligible(
                order_fn(model, task), model, task, diversity=diversity, case=case
            )
            if len(seeds) >= top_k:
                return model, task, seeds
        raise RuntimeError(
            "no cell with enough example seeds within the word limit"
        )

    def _dispersion_order(model, task):
        p = seed_values(model, task, "full_dispersion")
        return (p["vs_weighted"] - p["direct"]).sort_values(ascending=False).index

    h1_tests = tests[tests["hypothesis"] == "H1"].sort_values(
        "contrast", ascending=False
    )
    div_model, div_task, _ = pick_cell(
        h1_tests, _dispersion_order, diversity=True, case="Diversity"
    )
    div_candidates = take_eligible(
        _dispersion_order(str(div_model), str(div_task)),
        str(div_model),
        str(div_task),
        diversity=True,
        n=max(top_k, 10),
        case="Diversity",
    )
    div_seeds = div_candidates[:top_k]

    def _cosine_order(model, task):
        p = seed_values(model, task, "cosine")
        return (p["vs_weighted"] - p["direct"]).sort_values(ascending=True).index

    fid_tests = tests[
        (tests["hypothesis"] == "H2") & (tests["metric"] == "cosine")
    ].sort_values("contrast")
    fid_model, fid_task, fid_seeds = pick_cell(
        fid_tests, _cosine_order, case="Fidelity"
    )

    def _factual_order(model, task):
        p = seed_values(model, task, "slope_factual_to_narrative")
        return p["vs_weighted"].sort_values(ascending=True).index

    drift_tests = tests[
        (tests["hypothesis"] == "H3-factual")
        & (tests["metric"] == "factual_to_narrative")
    ].sort_values("contrast")
    drift_model, drift_task, drift_seeds = pick_cell(
        drift_tests, _factual_order, case="Drift (factual)"
    )

    def _rate_order(target: str):
        def order_index(model, task):
            """Entailment-rate examples.

            The seed-to-hop example is maximally low in the seed-to-hop rate
            under VS while the hop-to-seed rate is as high as possible; the
            hop-to-seed example is maximally low in the hop-to-seed rate while
            the seed-to-hop rate is as high as possible. Ties are broken by
            the VS cosine similarity then by the seed order.
            """
            ab = seed_values(model, task, "entail_ab_rate")
            ba = seed_values(model, task, "entail_ba_rate")
            cos = seed_values(model, task, "cosine")
            frame = pd.DataFrame(
                {
                    "ab_vs": ab["vs_weighted"],
                    "ba_vs": ba["vs_weighted"],
                    "cos_vs": cos["vs_weighted"],
                }
            )
            if target == "entail_ab_rate":
                order = frame.sort_values(
                    ["ab_vs", "ba_vs", "cos_vs"], ascending=[True, False, False]
                )
            else:
                order = frame.sort_values(
                    ["ba_vs", "ab_vs", "cos_vs"], ascending=[True, False, False]
                )
            return order.index

        return order_index

    h2_ab_tests = tests[
        (tests["hypothesis"] == "H2") & (tests["metric"] == "entail_ab_rate")
    ].sort_values("contrast")
    ab_model, ab_task, ab_seeds = pick_cell(
        h2_ab_tests, _rate_order("entail_ab_rate"), case="Fidelity seed-to-hop"
    )
    h2_ba_tests = tests[
        (tests["hypothesis"] == "H2") & (tests["metric"] == "entail_ba_rate")
    ].sort_values("contrast")
    ba_model, ba_task, ba_seeds = pick_cell(
        h2_ba_tests, _rate_order("entail_ba_rate"), case="Fidelity hop-to-seed"
    )

    def _abstract_order(model, task):
        p = seed_values(model, task, "slope_abstract_to_concrete")
        return p["vs_weighted"].sort_values(ascending=True).index

    abs_tests = tests[
        (tests["hypothesis"] == "H3-abstract")
        & (tests["metric"] == "abstract_to_concrete")
    ].sort_values("contrast")
    abs_model, abs_task, abs_seeds = pick_cell(
        abs_tests, _abstract_order, case="Drift (abstract)"
    )

    def _asymmetry_order(model, task):
        p = seed_values(model, task, "entail_asymmetry_rate")
        return (
            pd.DataFrame(
                {
                    "contrast": p["vs_weighted"] - p["direct"],
                    "vs": p["vs_weighted"],
                }
            )
            .sort_values(["contrast", "vs"], ascending=[False, False])
            .index
        )

    h4_tests = tests[tests["hypothesis"] == "H4"].sort_values(
        "contrast", ascending=False
    )
    h4_model, h4_task, h4_seeds = pick_cell(
        h4_tests, _asymmetry_order, case="Asymmetry"
    )

    return [
        {
            "case": "Diversity",
            "model": str(div_model),
            "config": config_for(div_model, div_task),
            "task": str(div_task),
            "seeds": [str(x) for x in div_seeds],
            "candidate_seeds": [str(x) for x in div_candidates],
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
            "case": "Drift (factual)",
            "model": str(drift_model),
            "config": config_for(drift_model, drift_task),
            "task": str(drift_task),
            "seeds": [str(x) for x in drift_seeds],
            "selection_estimand": "slope_factual_to_narrative",
        },
        {
            "case": "Fidelity seed-to-hop",
            "model": str(ab_model),
            "config": config_for(ab_model, ab_task),
            "task": str(ab_task),
            "seeds": ab_seeds,
            "selection_estimand": "entail_ab_rate",
        },
        {
            "case": "Fidelity hop-to-seed",
            "model": str(ba_model),
            "config": config_for(ba_model, ba_task),
            "task": str(ba_task),
            "seeds": ba_seeds,
            "selection_estimand": "entail_ba_rate",
        },
        {
            "case": "Drift (abstract)",
            "model": str(abs_model),
            "config": config_for(abs_model, abs_task),
            "task": str(abs_task),
            "seeds": [str(x) for x in abs_seeds],
            "selection_estimand": "slope_abstract_to_concrete",
        },
        {
            "case": "Asymmetry",
            "model": str(h4_model),
            "config": config_for(h4_model, h4_task),
            "task": str(h4_task),
            "seeds": h4_seeds,
            "selection_estimand": "entail_asymmetry_rate",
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
    df = pd.DataFrame(rows)
    chains = [int(r["chain"]) for r in recs]
    return df, accepted_sources, skipped, recs[0]["texts"][0], emb, chains


def compute_seed_rates(cell: dict, seed: str, logs_root: Path):
    """Accepted-chain check and seed text for a rate-only example case.

    The per-hop rates are merged in ``main`` from the stored all-hops
    entailment-rate trajectories; no embeddings are computed here.
    """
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
    chains = [int(r["chain"]) for r in recs]
    df = pd.DataFrame(
        {
            "model": cell["model"],
            "config": cell["config"],
            "task": cell["task"],
            "condition": cell["condition"],
            "msg_id": seed,
            "hop": np.arange(0, int(W.HOPS) + 1),
            "n_chains": len(recs),
            "cosine_to_seed": np.nan,
            "axis_abstract_to_concrete": np.nan,
            "axis_factual_to_narrative": np.nan,
        }
    )
    return df, accepted_sources, skipped, recs[0]["texts"][0], None, chains


def merge_rate_trajectories(merged: pd.DataFrame) -> pd.DataFrame:
    """Attach per-hop entailment rates averaged over the five chains."""
    path = rates_trajectories_path()
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run write_entailment_rates.py --all-hops first"
        )
    keys = ["model", "config", "task", "condition", "msg_id", "hop"]
    rates = pd.read_parquet(
        path, columns=keys + ["entail_ab", "entail_ba"]
    ).groupby(keys, as_index=False).agg(
        entail_ab_rate=("entail_ab", "mean"),
        entail_ba_rate=("entail_ba", "mean"),
    )
    rates["entail_asymmetry_rate"] = (
        rates["entail_ab_rate"] - rates["entail_ba_rate"]
    )
    merged = merged.drop(
        columns=[
            c
            for c in ("entail_ab_rate", "entail_ba_rate", "entail_asymmetry_rate")
            if c in merged.columns
        ]
    )
    merged = merged.merge(rates, on=keys, how="left")
    # At hop 0 the text is the seed itself, so both entailment rates are 1.0
    # and their difference is 0. The NLI scoring starts at hop 1.
    hop0 = merged["hop"] == 0
    merged.loc[hop0, "entail_ab_rate"] = 1.0
    merged.loc[hop0, "entail_ba_rate"] = 1.0
    merged.loc[hop0, "entail_asymmetry_rate"] = 0.0
    return merged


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
    ap.add_argument(
        "--cases",
        default=None,
        help="comma-separated case names to compute (default: all); other "
        "stored rows and case entries are kept",
    )
    args = ap.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")
    selected_names = (
        [x.strip() for x in args.cases.split(",") if x.strip()]
        if args.cases
        else None
    )

    logs_root, derived_root, hyp_pub = get_paths()
    if not logs_root.is_dir():
        print(f"no confirmatory logs under {logs_root}")
        return 0

    seeds_path = args.seeds_file or W.default_seeds_file()
    seeds_df = E.load_seed_manifest(seeds_path)
    exclude_dialogue = True
    keep = E.keep_seeds(seeds_df, exclude_dialogue)

    tasks, models, max_words = load_sampling_config(derived_root)
    print(f"example sampling tasks: {tasks}")
    print(f"example sampling models: {models}")
    print(f"example word limit: {max_words}")
    cases = select_example_cases(
        hyp_pub,
        top_k=args.top_k,
        tasks=tasks,
        models=models,
        logs_root=logs_root,
        max_words=max_words,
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

    if selected_names is not None:
        unknown = sorted(set(selected_names) - {c["case"] for c in cases})
        if unknown:
            raise SystemExit(f"unknown case name(s): {', '.join(unknown)}")
        cases = [c for c in cases if c["case"] in selected_names]
        cases_constrained = [
            c for c in cases_constrained if c["case"] in selected_names
        ]
    cases_constrained = [
        c for c in cases_constrained if c["case"] not in EXTRA_CASES
    ]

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
    for case in cases:
        for seed in case.get("candidate_seeds", []):
            if seed not in union_seeds[case["case"]]:
                union_seeds[case["case"]].append(seed)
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

    need_embed = any(c["case"] not in RATE_CASES for c in compute_cases)
    if need_embed:
        model, device = D.load_embedder(args.device)
        print(f"embedding model loaded on {device}", flush=True)
    else:
        model, device = None, None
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
        if case["case"] in RATE_CASES:
            df, accepted_sources, _skipped, seed_text, emb, chains = (
                compute_seed_rates(cell, seed, logs_root)
            )
        else:
            df, accepted_sources, _skipped, seed_text, emb, chains = compute_seed(
                cell, seed, logs_root, model, args.batch_size
            )
        frames.append(df)
        accepted_by_cell[
            f"{cell['model']}|{cell['config']}|{cell['task']}|{cell['condition']}|{seed}"
        ] = accepted_sources
        seed_texts[(case["case"], seed)] = seed_text
        if emb is not None:
            emb_by_seed[(case["case"], seed, cell["condition"])] = (emb, chains)

    merged = pd.concat(frames, ignore_index=True)
    merged = merge_rate_trajectories(merged)

    derived_root.mkdir(parents=True, exist_ok=True)
    traj_path = derived_root / "examples_figure_seed_trajectories.parquet"
    if selected_names is not None and traj_path.exists():
        old = pd.read_parquet(traj_path)
        for col in (
            "entail_ab_rate",
            "entail_ba_rate",
            "entail_asymmetry_rate",
        ):
            if col in old.columns:
                old = old.drop(columns=col)
        merged = pd.concat([old, merged], ignore_index=True)
        merged = merge_rate_trajectories(merged)
    # A seed can be selected by more than one case (for example a drift case
    # and the asymmetry case); merge the per-case rows on the shared key.
    keys = ["model", "config", "task", "condition", "msg_id", "hop"]
    merged = merged.groupby(keys, as_index=False).max()
    merged = merged.sort_values(
        ["model", "task", "condition", "msg_id", "hop"]
    ).reset_index(drop=True)
    merged = merged[TRAJECTORY_COLUMNS]
    W.atomic_write_parquet(merged, traj_path)

    # Per-chain PC1 trajectories for the examples-figure H1 panel only.
    pc1_cases = [c for c in compute_cases if c["case"] == "Diversity"]
    chain_pc1_rows, pc1_var_by_seed = _build_chain_pc1(emb_by_seed, pc1_cases)
    chain_pc1_df = None
    if chain_pc1_rows:
        chain_pc1_df = pd.DataFrame(chain_pc1_rows, columns=CHAIN_PC1_COLUMNS)
        pc1_path = derived_root / "examples_figure_chain_pc1.parquet"
        if selected_names is not None and pc1_path.exists():
            old_pc1 = pd.read_parquet(pc1_path)
            new_keys = set(
                zip(
                    chain_pc1_df["model"],
                    chain_pc1_df["task"],
                    chain_pc1_df["condition"],
                    chain_pc1_df["msg_id"],
                )
            )
            keep_mask = [
                (r.model, r.task, r.condition, r.msg_id) not in new_keys
                for r in old_pc1.itertuples()
            ]
            chain_pc1_df = pd.concat(
                [old_pc1[keep_mask], chain_pc1_df], ignore_index=True
            )
        chain_pc1_df = chain_pc1_df.sort_values(
            ["model", "task", "condition", "msg_id", "chain", "hop"]
        ).reset_index(drop=True)
        W.atomic_write_parquet(chain_pc1_df, pc1_path)
        print(
            f"wrote {pc1_path} "
            f"({len(chain_pc1_df)} rows; PC1 variance explained per seed: "
            + ", ".join(f"{k}={v:.3f}" for k, v in pc1_var_by_seed.items())
            + ")"
        )
    else:
        print("warning: no per-chain PC1 rows written (emb_by_seed empty)")

    def _write_json(path: Path, entries: list[dict], merge: bool):
        if merge and path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            by_name = {e["case"]: e for e in entries}
            out = []
            seen = set()
            for e in existing:
                name = e["case"]
                if name in by_name:
                    out.append(by_name[name])
                    seen.add(name)
                else:
                    out.append(e)
            for e in entries:
                if e["case"] not in seen:
                    out.append(e)
            entries = out
        W.atomic_write_text(
            path, json.dumps(entries, indent=2, ensure_ascii=False)
        )

    def write_cases_files(case_list, suffix: str, merge: bool):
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
        old_cases = [c for c in case_list if c["case"] not in EXTRA_CASES]
        extra_cases = [c for c in case_list if c["case"] in EXTRA_CASES]
        if old_cases:
            old_top1 = [e for e in cases_top1 if e["case"] not in EXTRA_CASES]
            old_topk = [e for e in cases_topk if e["case"] not in EXTRA_CASES]
            _write_json(
                derived_root / f"examples_figure_cases{suffix}.json",
                old_top1,
                merge,
            )
            _write_json(
                derived_root / f"examples_figure_cases_top{args.top_k}{suffix}.json",
                old_topk,
                merge,
            )
        if extra_cases:
            extra_top1 = [e for e in cases_top1 if e["case"] in EXTRA_CASES]
            extra_topk = [e for e in cases_topk if e["case"] in EXTRA_CASES]
            _write_json(
                derived_root / f"examples_figure_cases_extra{suffix}.json",
                extra_top1,
                merge,
            )
            _write_json(
                derived_root
                / f"examples_figure_cases_extra_top{args.top_k}{suffix}.json",
                extra_topk,
                merge,
            )
        return [e for e in cases_topk if e["case"] not in EXTRA_CASES], [
            e for e in cases_topk if e["case"] in EXTRA_CASES
        ]

    cases_topk, cases_extra_topk = write_cases_files(
        cases, "", selected_names is not None
    )
    cases_constrained_topk, cases_constrained_extra_topk = write_cases_files(
        cases_constrained, "_constrained", selected_names is not None
    )

    # B2 variant (main-text examples figure): same Fidelity and Drift examples;
    # diversity examples are the eligible seeds with the 10 largest dispersion
    # contrasts, ranked by the VS-minus-direct contrast in the PCA-1 hop-200
    # range. Written only on full runs.
    if selected_names is None and chain_pc1_df is not None:
        div_case = next(c for c in cases if c["case"] == "Diversity")
        rows = []
        for seed in div_case.get("candidate_seeds", []):
            sub = chain_pc1_df[
                (chain_pc1_df["model"] == div_case["model"])
                & (chain_pc1_df["task"] == div_case["task"])
                & (chain_pc1_df["msg_id"] == seed)
                & (chain_pc1_df["hop"] == int(W.HOPS))
            ]
            if sub.empty:
                continue
            r_d = sub[sub["condition"] == "direct"]["pc1"]
            r_v = sub[sub["condition"] == "vs_weighted"]["pc1"]
            if r_d.empty or r_v.empty:
                continue
            contrast = float(r_v.max() - r_v.min()) - float(
                r_d.max() - r_d.min()
            )
            rows.append((seed, contrast))
        rows.sort(key=lambda t: t[1], reverse=True)
        b2_div = [seed for seed, _ in rows][: args.top_k]
        if len(b2_div) >= args.top_k:
            top1_by_case = {
                e["case"]: e for e in cases_topk + cases_extra_topk
            }

            def _top1(entry):
                ex = entry["examples"][0]
                return {
                    "case": entry["case"],
                    "model": entry["model"],
                    "config": entry["config"],
                    "task": entry["task"],
                    "seed": ex["seed"],
                    "selection_estimand": entry["selection_estimand"],
                    "seed_text": ex["seed_text"],
                }

            b2_div_top1 = {
                "case": "Diversity",
                "model": div_case["model"],
                "config": div_case["config"],
                "task": div_case["task"],
                "seed": b2_div[0],
                "selection_estimand": "pca1_range_contrast",
                "seed_text": seed_texts.get(("Diversity", b2_div[0])),
            }
            b2_div_topk = {
                "case": "Diversity",
                "model": div_case["model"],
                "config": div_case["config"],
                "task": div_case["task"],
                "selection_estimand": "pca1_range_contrast",
                "examples": [
                    {
                        "rank": i,
                        "seed": seed,
                        "seed_text": seed_texts.get(("Diversity", seed)),
                    }
                    for i, seed in enumerate(b2_div, start=1)
                ],
            }
            b2_top1 = [
                b2_div_top1,
                _top1(top1_by_case["Fidelity"]),
                _top1(top1_by_case["Drift (abstract)"]),
            ]
            b2_topk = [
                b2_div_topk,
                top1_by_case["Fidelity"],
                top1_by_case["Drift (abstract)"],
            ]
            _write_json(
                derived_root / "examples_figure_cases_b2.json", b2_top1, False
            )
            _write_json(
                derived_root
                / f"examples_figure_cases_top{args.top_k}_b2.json",
                b2_topk,
                False,
            )
            print(
                "wrote B2 cases (diversity PCA-1 range contrast): "
                + ", ".join(f"{s} ({c:.3f})" for s, c in rows[: args.top_k])
            )
        else:
            print("warning: not enough B2 diversity candidates; B2 files not written")

    # Sanity check: hop-200 cosine should match the stored per-seed estimand.
    pe = pd.read_parquet(hyp_pub / "per_seed_estimands.parquet")
    last = merged[merged["hop"] == int(W.HOPS)]
    diffs = []
    for _, row in last.iterrows():
        if pd.isna(row["cosine_to_seed"]):
            continue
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

    meta_path = derived_root / "examples_figure_seed_trajectories.meta.json"
    old_meta = {}
    if selected_names is not None and meta_path.exists():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_cases = old_meta.get("cases") or []
    old_extra = old_meta.get("cases_extra") or []
    old_constrained = old_meta.get("cases_constrained") or []
    new_cases = cases_topk or old_cases
    new_constrained = cases_constrained_topk or old_constrained
    new_extra = cases_extra_topk or old_extra
    old_sources = old_meta.get("accepted_sources") or {}
    all_sources = {**old_sources, **accepted_by_cell}
    old_pc1 = (old_meta.get("chain_pc1") or {}).get("var_explained") or {}
    all_pc1 = {
        **old_pc1,
        **{f"{case}|{seed}": var for (case, seed), var in pc1_var_by_seed.items()},
    }
    W.atomic_write_text(
        meta_path,
        json.dumps(
            {
                "version": SCRIPT_VERSION,
                "purpose": "examples figure only (main and top-k seeds per hypothesis)",
                "embedding_model": EMBEDDING_MODEL_NAME,
                "device": device or old_meta.get("device"),
                "dialogue_excluded": exclude_dialogue,
                "generated_at": datetime.now(UTC).isoformat(),
                "axes": list(AXES_TO_COMPUTE),
                "rate_cases": list(RATE_CASES),
                "cases": new_cases,
                "cases_extra": new_extra,
                "cases_constrained": new_constrained,
                "chain_pc1": {
                    "path": "examples_figure_chain_pc1.parquet",
                    "fit_conditions": list(PC1_FIT_CONDITIONS),
                    "centering": "hop-0 mean subtracted",
                    "sign": "flipped so vs_weighted hop-200 mean is positive",
                    "var_explained": all_pc1,
                },
                "n_cells": len({
                    (cell["model"], cell["config"], cell["task"], cell["condition"])
                    for cells in cells_by_case.values()
                    for cell in cells
                }),
                "n_jobs": len(jobs),
                "n_rows": int(len(merged)),
                "max_abs_hop200_cosine_diff": max_diff,
                "accepted_sources": all_sources,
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

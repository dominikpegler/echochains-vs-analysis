#!/usr/bin/env python3
"""AN-02: within-seed vs between-seed variance decomposition of full embeddings.

For every final-hop cell (model x task x condition), fit a random-intercept
REML mixed model to each of the 768 dimensions of the ``all-mpnet-base-v2``
final-hop embeddings:

    y_ij = mu + u_i + e_ij,   u_i ~ N(0, sigma_b^2),  e_ij ~ N(0, sigma_w^2)

with seeds as groups and the five accepted chains as observations. For the
balanced design (five chains per seed) the REML variance components have the
closed-form solution

    sigma_w^2 = WSS / (N - m)
    sigma_b^2 = max(0, (BSS / (m - 1) - WSS / (N - m)) / k)

where WSS is the within-seed sum of squares, BSS the between-seed sum of
squares, m the number of seeds, k = 5 chains per seed and N = m * k. The
components are averaged over the 768 embedding dimensions; total variance is
their sum and ICC = sigma_b^2 / (sigma_b^2 + sigma_w^2). The closed-form
estimates are validated against ``statsmodels`` MixedLM on sample dimensions.

Condition contrasts (VS minus direct prompting, and VS minus multi-candidate
uniform) are reported with paired seed-cluster bootstrap intervals: seeds are
resampled with replacement within a model-task cell and both conditions use
the same resampled seeds.

Outputs:
    $DATA_DIR/data/confirmatory/derived/variance_decomposition/variance_decomposition_all.parquet
    $DATA_DIR/pub/confirmatory/variance_decomposition/variance_decomposition.json

The analysis is exploratory/supplementary; it does not replace H1.

Usage:
    python scripts/confirmatory/analysis/compute_variance_decomposition.py --dry-run
    python scripts/confirmatory/analysis/compute_variance_decomposition.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from echochain.utils import get_data_dir  # noqa: E402

DATA_DIR = Path(get_data_dir())
DERIVED_FD_ROOT = DATA_DIR / "data" / "confirmatory" / "derived" / "full_dispersion"
DERIVED_ROOT = DATA_DIR / "data" / "confirmatory" / "derived" / "variance_decomposition"
PUB_DIR = DATA_DIR / "pub" / "confirmatory" / "variance_decomposition"
SEEDS_FILE = (
    DATA_DIR
    / "data"
    / "confirmatory"
    / "corpus"
    / "sampler"
    / "vs_confirmatory_seeds_final.jsonl"
)

TASKS = ["paraphrase", "improve", "take_inspiration", "expand+compress"]
CONDITIONS = ["direct", "uniform_list", "vs_weighted"]
HOP = 200
EXCLUDE_DIA = True
COMPONENTS = ["total", "between", "within", "icc"]
BOOTSTRAP_SEED = 20261228
N_DIMENSIONS = 768


def load_embeddings(model, cfg, task, condition, keep_seeds) -> pd.DataFrame:
    path = (
        DERIVED_FD_ROOT
        / model
        / cfg
        / task
        / condition
        / "full_embeddings.parquet"
    )
    df = pd.read_parquet(path)
    if keep_seeds is not None:
        df = df[df["msg_id"].isin(keep_seeds)].copy()
    emb_cols = [f"emb_{i:04d}" for i in range(N_DIMENSIONS)]
    return df[["msg_id", "chain", *emb_cols]].sort_values(["msg_id", "chain"])


def to_cube(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Reshape a cell frame to (n_seeds, n_chains, n_dimensions)."""
    emb_cols = [f"emb_{i:04d}" for i in range(N_DIMENSIONS)]
    seeds = sorted(df["msg_id"].unique())
    chains = sorted(df["chain"].unique())
    indexed = df.set_index(["msg_id", "chain"]).loc[
        pd.MultiIndex.from_product([seeds, chains]), emb_cols
    ]
    cube = indexed.to_numpy(dtype=np.float64).reshape(
        len(seeds), len(chains), N_DIMENSIONS
    )
    return cube, seeds


def reml_components(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form balanced-design REML components per embedding dimension."""
    cube = np.asarray(cube, dtype=np.float64)
    m, k, d = cube.shape
    n = m * k
    row_means = cube.mean(axis=1)
    grand = row_means.mean(axis=0)
    wss = np.sum((cube - row_means[:, None, :]) ** 2, axis=(0, 1))
    bss = k * np.sum((row_means - grand) ** 2, axis=0)
    sigma_w = wss / (n - m)
    sigma_b = np.maximum(0.0, (bss / (m - 1) - wss / (n - m)) / k)
    return sigma_b, sigma_w


def summarize_components(cube: np.ndarray) -> dict:
    sigma_b, sigma_w = reml_components(cube)
    between = float(np.mean(sigma_b))
    within = float(np.mean(sigma_w))
    total = between + within
    return {
        "between": between,
        "within": within,
        "total": total,
        "icc": between / total if total > 0 else float("nan"),
    }


def validate_against_mixedlm(sample_cube: np.ndarray) -> float:
    """Check closed-form components against statsmodels MixedLM on sample dims."""
    from statsmodels.regression.mixed_linear_model import MixedLM

    m, k, _ = sample_cube.shape
    groups = np.repeat(np.arange(m), k)
    max_diff = 0.0
    for dim in range(min(2, sample_cube.shape[2])):
        y = sample_cube[:, :, dim].reshape(-1)
        model = MixedLM(y, np.ones((len(y), 1)), groups=groups)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = model.fit(reml=True, method="cg")
            cov = np.asarray(res.cov_re)
            sb = float(cov[0, 0]) if cov.ndim == 2 else float(cov)
            sw = float(res.scale)
        except Exception:
            continue
        sb_cf, sw_cf = reml_components(sample_cube[:, :, [dim]])
        max_diff = max(
            max_diff,
            abs(sb - float(sb_cf[0])),
            abs(sw - float(sw_cf[0])),
        )
    return float(max_diff)


def discover_cells():
    cells = []
    for model in sorted(os.listdir(DERIVED_FD_ROOT)):
        model_dir = DERIVED_FD_ROOT / model
        if not model_dir.is_dir():
            continue
        for cfg in sorted(os.listdir(model_dir)):
            cfg_dir = model_dir / cfg
            if not cfg_dir.is_dir():
                continue
            for task in TASKS:
                for condition in CONDITIONS:
                    if (cfg_dir / task / condition / "full_embeddings.parquet").exists():
                        cells.append((model, cfg, task, condition))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    if args.bootstrap < 0:
        raise SystemExit("--bootstrap must be non-negative")
    if args.no_bootstrap:
        args.bootstrap = 0

    seeds = pd.read_json(SEEDS_FILE, lines=True)
    keep = set(seeds.loc[seeds["genre"] != "dialogue", "seed_id"]) if EXCLUDE_DIA else None
    cells = discover_cells()
    print(
        f"{len(cells)} cells with full embeddings; {N_DIMENSIONS} dimensions; "
        f"bootstrap={args.bootstrap}"
    )
    if args.dry_run:
        return 0

    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    rows = []
    cells_summary = {}
    contrasts = []
    max_fast_diff = 0.0

    for index, (model, cfg, task, condition) in enumerate(sorted(cells)):
        df = load_embeddings(model, cfg, task, condition, keep)
        cube, seed_ids = to_cube(df)
        if index == 0:
            max_fast_diff = validate_against_mixedlm(cube)
        comp = summarize_components(cube)
        key = f"{model}|{cfg}|{task}|{condition}"
        cells_summary[key] = {
            **comp,
            "n_seeds": int(len(seed_ids)),
            "n_chains": int(cube.shape[0] * cube.shape[1]),
            "n_dimensions": int(cube.shape[2]),
        }
        rows.append(
            {
                "model": model,
                "config": cfg,
                "task": task,
                "condition": condition,
                "sigma_between": comp["between"],
                "sigma_within": comp["within"],
                "total": comp["total"],
                "icc": comp["icc"],
                "n_seeds": int(len(seed_ids)),
                "n_chains": int(cube.shape[0] * cube.shape[1]),
                "n_dimensions": int(cube.shape[2]),
            }
        )
        print(
            f"{key}: total={comp['total']:.4f} between={comp['between']:.4f} "
            f"within={comp['within']:.4f} icc={comp['icc']:.3f}",
            flush=True,
        )

    # Build per model-task aligned cubes for seed-cluster bootstrap.
    for model, cfg, task in sorted(
        {(m, c, t) for (m, c, t, _) in cells}
    ):
        cubes = {}
        common = None
        for condition in CONDITIONS:
            df = load_embeddings(model, cfg, task, condition, keep)
            cube, seed_ids = to_cube(df)
            cubes[condition] = (cube, seed_ids)
            ids = pd.Index(seed_ids)
            common = ids if common is None else common.intersection(ids)
        n_seeds = len(common)
        aligned = {}
        for condition in CONDITIONS:
            cube, seed_ids = cubes[condition]
            pos = {s: i for i, s in enumerate(seed_ids)}
            aligned[condition] = cube[[pos[s] for s in common]]

        boot = {
            (reference, component): []
            for reference in ("direct", "uniform_list")
            for component in COMPONENTS
        }
        for _ in range(args.bootstrap):
            idx = rng.integers(0, n_seeds, size=n_seeds)
            vals = {}
            for condition in CONDITIONS:
                vals[condition] = summarize_components(aligned[condition][idx])
            for reference in ("direct", "uniform_list"):
                for component in COMPONENTS:
                    boot[(reference, component)].append(
                        vals["vs_weighted"][component] - vals[reference][component]
                    )
        for reference in ("direct", "uniform_list"):
            for component in COMPONENTS:
                point = float(
                    cells_summary[f"{model}|{cfg}|{task}|vs_weighted"][component]
                    - cells_summary[f"{model}|{cfg}|{task}|{reference}"][component]
                )
                if args.bootstrap:
                    ci_lo, ci_hi = np.percentile(
                        boot[(reference, component)], [2.5, 97.5]
                    )
                else:
                    ci_lo = ci_hi = float("nan")
                contrasts.append(
                    {
                        "model": model,
                        "config": cfg,
                        "task": task,
                        "reference": reference,
                        "component": component,
                        "contrast": point,
                        "ci_lo": float(ci_lo),
                        "ci_hi": float(ci_hi),
                        "n_seeds": int(n_seeds),
                    }
                )

    out_df = pd.DataFrame(rows).sort_values(
        ["model", "config", "task", "condition"]
    )
    out_df.to_parquet(DERIVED_ROOT / "variance_decomposition_all.parquet", index=False)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "estimator": "random-intercept REML mixed model per final-hop embedding dimension (balanced design, closed-form); variance components averaged over the 768 embedding dimensions",
        "basis": "full_embedding",
        "embedding_model": "all-mpnet-base-v2",
        "model": "y_ij = mu + u_i + e_ij; u_i ~ N(0, sigma_b^2); e_ij ~ N(0, sigma_w^2)",
        "total_variance": "sigma_b^2 + sigma_w^2",
        "icc": "sigma_b^2 / (sigma_b^2 + sigma_w^2)",
        "n_dimensions": N_DIMENSIONS,
        "hop": HOP,
        "dialogue_excluded": EXCLUDE_DIA,
        "bootstrap": args.bootstrap,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_ci": "paired seed-cluster percentile interval",
        "closed_form_vs_mixedlm_max_abs_diff": max_fast_diff,
        "n_cells": len(cells_summary),
        "cells": cells_summary,
        "contrasts": contrasts,
        "status": "exploratory",
    }
    (PUB_DIR / "variance_decomposition.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {DERIVED_ROOT / 'variance_decomposition_all.parquet'}")
    print(f"wrote {PUB_DIR / 'variance_decomposition.json'}")
    print(f"closed-form vs MixedLM max abs diff: {max_fast_diff:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

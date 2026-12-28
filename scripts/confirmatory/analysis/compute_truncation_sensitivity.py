#!/usr/bin/env python3
"""AN-04: complete-case truncation sensitivity analysis.

The truncation audit shows that most accepted chains fit the embedding
(384-token) and NLI (512-token) limits, but truncation is concentrated in a few
direct-prompting cells. This script implements the complete-case sensitivity
analysis (option b): for each model-task cell, a seed is excluded across all
three conditions when any of its accepted chains has an over-limit final-hop
text (embedding tokenizer) or seed-hop pair (NLI tokenizer). The affected
hypothesis tests (H1-H5) are then rerun on the retained seeds with the same
paired tests and BH family as the primary analysis.

Outputs:
    $DATA_DIR/data/confirmatory/derived/truncation_sensitivity/chain_truncation_flags.parquet
    $DATA_DIR/data/confirmatory/derived/truncation_sensitivity/tests_full.parquet
    $DATA_DIR/data/confirmatory/derived/truncation_sensitivity/tests_complete_case.parquet
    $DATA_DIR/pub/confirmatory/truncation_sensitivity/truncation_sensitivity.json

Usage:
    python scripts/confirmatory/analysis/compute_truncation_sensitivity.py --dry-run
    python scripts/confirmatory/analysis/compute_truncation_sensitivity.py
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
from scipy.stats import t as t_dist, ttest_rel
from dotenv import load_dotenv

SCRIPTS_DIR = Path(__file__).resolve().parent
PREPROC_DIR = SCRIPTS_DIR.parent / "preprocessing"
if str(PREPROC_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROC_DIR))

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from echochain.utils import get_data_dir  # noqa: E402
import write_stats_confirmatory as W  # noqa: E402
import write_entailment_rates as E  # noqa: E402

DATA_DIR = Path(get_data_dir())
LOGS_ROOT = DATA_DIR / "data" / "confirmatory" / "logs"
STATS_ROOT = DATA_DIR / "data" / "confirmatory" / "stats"
DERIVED_ROOT = DATA_DIR / "data" / "confirmatory" / "derived" / "truncation_sensitivity"
PUB_DIR = DATA_DIR / "pub" / "confirmatory" / "truncation_sensitivity"
AUDIT_FILE = DATA_DIR / "pub" / "confirmatory" / "truncation_audit" / "truncation_audit.json"
ENTAILMENT_RATES_FILE = (
    DATA_DIR
    / "data"
    / "confirmatory"
    / "derived"
    / "entailment_rates"
    / "entailment_rates_all.parquet"
)
SEEDS_FILE = (
    DATA_DIR
    / "data"
    / "confirmatory"
    / "corpus"
    / "sampler"
    / "vs_confirmatory_seeds_final.jsonl"
)
FULL_DISPERSION_FILE = (
    DATA_DIR
    / "data"
    / "confirmatory"
    / "derived"
    / "full_dispersion"
    / "full_dispersion_all.parquet"
)

TASKS = ["paraphrase", "improve", "take_inspiration", "expand+compress"]
CONDITIONS = ["direct", "uniform_list", "vs_weighted"]
VALIDATED_AXES = ["valence_neg_to_pos", "factual_to_narrative", "abstract_to_concrete"]
HOP = 200
EMB_LIMIT = 384
NLI_LIMIT = 512
EMB_TOKENIZER = "sentence-transformers/all-mpnet-base-v2"
NLI_TOKENIZER = "microsoft/deberta-large-mnli"
EXCLUDE_DIA = True
DIRECTION = {"H1": 1, "H2": -1, "H3-abstract": -1, "H3-factual": -1, "H4": 1, "H5": 1}
H2_METRICS = ["cosine", "entail_ab_rate", "entail_ba_rate"]
H3_HYPOTHESIS = {
    "abstract_to_concrete": "H3-abstract",
    "factual_to_narrative": "H3-factual",
}


def accepted(df: pd.DataFrame, keep_seeds: set[str] | None) -> pd.DataFrame:
    d = df.copy()
    if keep_seeds is not None:
        d = d[d["msg_id"].isin(keep_seeds)].copy()
    d["rep"] = d["rep"].fillna(-1).astype(int) if "rep" in d else -1
    keys = ["msg_id", "chain"]
    best = (
        d[keys + ["rep"]]
        .drop_duplicates()
        .sort_values(keys + ["rep"])
        .drop_duplicates(keys, keep="last")
    )
    return d.merge(best, on=keys + ["rep"], how="inner")


# ---------------------------------------------------------------------------
# Truncation flags
# ---------------------------------------------------------------------------


def build_exclusion_table(seeds_df: pd.DataFrame, keep: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    from transformers import AutoTokenizer

    emb_tok = AutoTokenizer.from_pretrained(EMB_TOKENIZER)
    nli_tok = AutoTokenizer.from_pretrained(NLI_TOKENIZER)

    def ntok(tok, a, b=None):
        enc = (
            tok(a, b, add_special_tokens=True, truncation=False)
            if b is not None
            else tok(a, add_special_tokens=True, truncation=False)
        )
        return len(enc["input_ids"])

    plan = E.build_plan(LOGS_ROOT, DERIVED_ROOT, keep)
    flag_rows = []
    for key, cell in sorted(plan.items()):
        records, _, _ = E.select_accepted_records(cell, LOGS_ROOT)
        for rec in records:
            final_tokens = ntok(emb_tok, rec["hop_text"])
            pair_tokens = ntok(nli_tok, rec["seed_text"], rec["hop_text"])
            flag_rows.append(
                {
                    "model": cell["model"],
                    "config": cell["config"],
                    "task": cell["task"],
                    "condition": cell["condition"],
                    "msg_id": rec["msg_id"],
                    "chain": int(rec["chain"]),
                    "final_tokens": int(final_tokens),
                    "pair_tokens": int(pair_tokens),
                    "final_over": int(final_tokens > EMB_LIMIT),
                    "pair_over": int(pair_tokens > NLI_LIMIT),
                }
            )
        print(
            f"tokenized {cell['model']} / {cell['task']} / {cell['condition']}: "
            f"{len(records)} chains",
            flush=True,
        )
    flags = pd.DataFrame(flag_rows)
    flags["any_over"] = (flags["final_over"] == 1) | (flags["pair_over"] == 1)
    return flags, flags


# ---------------------------------------------------------------------------
# Hypothesis tests (mirrors analysis_02_hypothesis_tests.ipynb)
# ---------------------------------------------------------------------------


def paired_test(vs_mean, ref_mean, eligible):
    diff = (vs_mean - ref_mean).loc[eligible]
    n = len(diff)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    half = float(t_dist.ppf(0.975, n - 1) * se)
    p = float(ttest_rel(vs_mean.loc[eligible], ref_mean.loc[eligible]).pvalue)
    return {"n_seeds": n, "contrast": mean, "ci_lo": mean - half, "ci_hi": mean + half, "p": p}


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    n = p_values.size
    order = np.argsort(p_values)
    scaled = p_values[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def run_family(test_frames):
    fam_tests = pd.concat(test_frames, ignore_index=True)
    fam_tests["p"] = fam_tests["p"].fillna(1.0)
    counts_model = fam_tests.groupby("model").size()
    assert counts_model.eq(32).all(), counts_model
    counts_task = fam_tests.groupby(["model", "task"]).size()
    assert counts_task.eq(8).all(), counts_task
    fam_tests["p_bh"] = fam_tests.groupby("model", group_keys=False)["p"].transform(
        bh_adjust
    )
    fam_tests["reject"] = fam_tests["p_bh"] < 0.05
    fam_tests["predicted_sign"] = np.sign(fam_tests["contrast"]) == fam_tests[
        "hypothesis"
    ].map(DIRECTION)
    fam_tests["supported_test"] = fam_tests["reject"] & fam_tests["predicted_sign"]
    fam_verdict = (
        fam_tests.groupby(["model", "task", "hypothesis"])["supported_test"]
        .all()
        .rename("supported")
        .reset_index()
    )
    fam_summary = (
        fam_verdict.groupby(["model", "hypothesis"])["supported"]
        .agg(tasks_supported="sum", tasks_tested="count")
        .reset_index()
    )
    return fam_tests, fam_verdict, fam_summary


class SensitivityTester:
    def __init__(self, keep_seeds, exclusions, rates, full_dispersion):
        self.keep = keep_seeds
        self.exclusions = exclusions  # {(model, task): set(seed)}
        self.rates = rates
        self.full_dispersion = full_dispersion

    def allowed(self, model, task):
        excluded = self.exclusions.get((model, task), set())
        base = set(self.keep) if self.keep is not None else None
        if excluded:
            if base is None:
                raise RuntimeError("dialogue filter must be active for exclusions")
            base = base - excluded
        return base

    def axis_cumulative(self, model, cfg, task, condition):
        df = pd.read_csv(
            Path(STATS_ROOT, model, cfg, task, condition, "axis_cumulative_long.csv")
        )
        return accepted(df, self.allowed(model, task))

    def final_metrics(self, model, cfg, task, condition, metric):
        df = pd.read_csv(
            Path(STATS_ROOT, model, cfg, task, condition, "metrics_last_hop_cumulative.csv"),
            usecols=["msg_id", "chain", "rep", "metric", "value"],
        )
        df = df.loc[df["metric"] == metric]
        return accepted(df, self.allowed(model, task))

    def per_seed_full_dispersion(self, model, cfg, task, condition):
        allowed = self.allowed(model, task)
        d = self.full_dispersion.loc[
            (self.full_dispersion["model"] == model)
            & (self.full_dispersion["config"] == cfg)
            & (self.full_dispersion["task"] == task)
            & (self.full_dispersion["condition"] == condition)
        ]
        if allowed is not None:
            d = d.loc[d["msg_id"].isin(allowed)]
        indexed = d.set_index("msg_id")
        return indexed["full_dispersion"], indexed["n_chains"]

    def per_seed_sigma(self, model, cfg, task, condition):
        ax = self.axis_cumulative(model, cfg, task, condition)
        last = ax[ax["hop"] == HOP]
        n_chains = last.groupby("msg_id")["chain"].nunique()
        var = last.groupby("msg_id")[VALIDATED_AXES].var(ddof=1)
        return var.mean(axis=1), n_chains

    def per_seed_slope(self, model, cfg, task, condition, axis):
        ax = self.axis_cumulative(model, cfg, task, condition)
        slopes = (
            ax.groupby(["msg_id", "chain"])
            .apply(
                lambda g: float(np.polyfit(g["hop"], g[axis], 1)[0]),
                include_groups=False,
            )
            .rename("slope")
            .reset_index()
        )
        return slopes.groupby("msg_id")["slope"].mean(), slopes.groupby("msg_id")["slope"].size()

    def per_seed_rates(self, model, cfg, task, condition):
        allowed = self.allowed(model, task)
        d = self.rates.loc[
            (self.rates["model"] == model)
            & (self.rates["config"] == cfg)
            & (self.rates["task"] == task)
            & (self.rates["condition"] == condition)
        ]
        if allowed is not None:
            d = d.loc[d["msg_id"].isin(allowed)]
        chain_rates = d.groupby("msg_id")[["entail_ab", "entail_ba"]].mean()
        return chain_rates, d.groupby("msg_id")["entail_ab"].size()

    def per_seed_h2_metric(self, model, cfg, task, condition, metric):
        if metric == "cosine":
            df = self.final_metrics(model, cfg, task, condition, "cosine")
            return df.groupby("msg_id")["value"].mean(), df.groupby("msg_id")["value"].size()
        if metric in ("entail_ab_rate", "entail_ba_rate"):
            rates, n = self.per_seed_rates(model, cfg, task, condition)
            return rates[metric.replace("_rate", "")], n
        raise ValueError(metric)

    def per_seed_h4(self, model, cfg, task, condition):
        rates, n = self.per_seed_rates(model, cfg, task, condition)
        return rates["entail_ab"] - rates["entail_ba"], n

    def collect(self):
        configs = []
        for model in sorted(os.listdir(STATS_ROOT)):
            if not Path(STATS_ROOT, model).is_dir():
                continue
            for cfg in sorted(os.listdir(Path(STATS_ROOT, model))):
                if Path(STATS_ROOT, model, cfg).is_dir():
                    configs.append((model, cfg))

        h1_rows, h5_rows, h2_rows, h3_rows, h4_rows = [], [], [], [], []
        for model, cfg in configs:
            for task in TASKS:
                vs_disp, vs_n = self.per_seed_full_dispersion(
                    model, cfg, task, "vs_weighted"
                )
                ref_disp, ref_n = self.per_seed_full_dispersion(
                    model, cfg, task, "direct"
                )
                elig = vs_n.index[(vs_n == 5) & (ref_n == 5)]
                h1_rows.append(
                    {
                        "hypothesis": "H1",
                        "model": model,
                        "config": cfg,
                        "task": task,
                        "metric": "full_dispersion",
                        **paired_test(vs_disp, ref_disp, elig),
                    }
                )
                uni_disp, uni_n = self.per_seed_full_dispersion(
                    model, cfg, task, "uniform_list"
                )
                elig5 = vs_n.index[(vs_n == 5) & (uni_n == 5)]
                h5_rows.append(
                    {
                        "hypothesis": "H5",
                        "model": model,
                        "config": cfg,
                        "task": task,
                        "metric": "full_dispersion",
                        **paired_test(vs_disp, uni_disp, elig5),
                    }
                )
                for metric in H2_METRICS:
                    vs_m, vs_mn = self.per_seed_h2_metric(
                        model, cfg, task, "vs_weighted", metric
                    )
                    ref_m, ref_mn = self.per_seed_h2_metric(
                        model, cfg, task, "direct", metric
                    )
                    elig2 = vs_mn.index[(vs_mn == 5) & (ref_mn == 5)]
                    h2_rows.append(
                        {
                            "hypothesis": "H2",
                            "model": model,
                            "config": cfg,
                            "task": task,
                            "metric": metric,
                            **paired_test(vs_m, ref_m, elig2),
                        }
                    )
                for axis in ["abstract_to_concrete", "factual_to_narrative"]:
                    vs_s, vs_sn = self.per_seed_slope(
                        model, cfg, task, "vs_weighted", axis
                    )
                    ref_s, ref_sn = self.per_seed_slope(
                        model, cfg, task, "direct", axis
                    )
                    elig3 = vs_sn.index[(vs_sn == 5) & (ref_sn == 5)]
                    h3_rows.append(
                        {
                            "hypothesis": H3_HYPOTHESIS[axis],
                            "model": model,
                            "config": cfg,
                            "task": task,
                            "metric": axis,
                            **paired_test(vs_s, ref_s, elig3),
                        }
                    )
                vs_a, vs_an = self.per_seed_h4(model, cfg, task, "vs_weighted")
                ref_a, ref_an = self.per_seed_h4(model, cfg, task, "direct")
                elig4 = vs_an.index[(vs_an == 5) & (ref_an == 5)]
                h4_rows.append(
                    {
                        "hypothesis": "H4",
                        "model": model,
                        "config": cfg,
                        "task": task,
                        "metric": "entailment_asymmetry_rate",
                        **paired_test(vs_a, ref_a, elig4),
                    }
                )
        frames = [
            pd.DataFrame(h1_rows),
            pd.DataFrame(h2_rows),
            pd.DataFrame(h3_rows),
            pd.DataFrame(h4_rows),
            pd.DataFrame(h5_rows),
        ]
        return run_family(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--flags-only",
        action="store_true",
        help="recompute only the truncation flags and stop",
    )
    ap.add_argument(
        "--force-flags",
        action="store_true",
        help="re-tokenize logs even if chain_truncation_flags.parquet exists",
    )
    args = ap.parse_args()

    seeds = pd.read_json(SEEDS_FILE, lines=True)
    keep = set(seeds.loc[seeds["genre"] != "dialogue", "seed_id"]) if EXCLUDE_DIA else None
    print(f"{len(keep) if keep is not None else 'all'} seeds after dialogue filter")
    if args.dry_run:
        return 0

    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)

    flags_path = DERIVED_ROOT / "chain_truncation_flags.parquet"
    if flags_path.exists() and not args.force_flags:
        flags = pd.read_parquet(flags_path)
        print(f"using existing flags: {flags_path}")
    else:
        flags, _ = build_exclusion_table(seeds, keep)
        flags.to_parquet(flags_path, index=False)

    # Summary check against the truncation audit overall figures.
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8")) if AUDIT_FILE.exists() else {}
    check = {
        "n_chains": int(len(flags)),
        "n_final_over": int(flags["final_over"].sum()),
        "n_pair_over": int(flags["pair_over"].sum()),
    }
    print("flag check:", check)
    if audit:
        overall = audit.get("hop_texts", {}).get("overall", {})
        print(
            "audit check:",
            {
                "n_chains": overall.get("n_final"),
                "n_final_over": overall.get("n_final_over"),
                "n_pair_over": overall.get("nli_over"),
            },
        )

    # Seed-level exclusions per model-task cell, across conditions.
    seed_flags = (
        flags.groupby(["model", "config", "task", "msg_id"])["any_over"]
        .any()
        .reset_index()
    )
    exclusions = {}
    for (model, task), g in seed_flags.groupby(["model", "task"]):
        exclusions[(model, task)] = set(g.loc[g["any_over"], "msg_id"])
    affected = {k: sorted(v) for k, v in exclusions.items() if v}
    if args.flags_only:
        print("affected cells:", {f"{m}|{t}": len(v) for (m, t), v in affected.items()})
        return 0

    rates = pd.read_parquet(ENTAILMENT_RATES_FILE)
    full_dispersion = pd.read_parquet(FULL_DISPERSION_FILE)
    full_tester = SensitivityTester(keep, {}, rates, full_dispersion)
    full_tests, full_verdict, full_summary = full_tester.collect()
    sens_tester = SensitivityTester(keep, exclusions, rates, full_dispersion)
    sens_tests, sens_verdict, sens_summary = sens_tester.collect()

    full_tests.to_parquet(DERIVED_ROOT / "tests_full.parquet", index=False)
    sens_tests.to_parquet(DERIVED_ROOT / "tests_complete_case.parquet", index=False)

    # Validation against the published primary outcomes.
    def counts(summary):
        return {
            f"{hypothesis}": int(
                summary.loc[summary["hypothesis"] == hypothesis, "tasks_supported"].sum()
            )
            for hypothesis in ["H1", "H2", "H3-abstract", "H3-factual", "H4", "H5"]
        }

    full_counts = counts(full_summary)
    sens_counts = counts(sens_summary)
    print("full counts:", full_counts)
    print("sensitivity counts:", sens_counts)
    expected = {
        "H1": 16,
        "H2": 8,
        "H3-abstract": 5,
        "H3-factual": 9,
        "H4": 2,
        "H5": 7,
    }
    if full_counts != expected:
        print("WARNING: full-sample counts differ from expected primary outcomes", expected)

    comparison_keys = ["hypothesis", "model", "config", "task", "metric"]
    merged = full_tests.merge(
        sens_tests,
        on=comparison_keys,
        suffixes=("_full", "_sens"),
        how="outer",
    )
    for col in ("reject", "supported_test"):
        merged[f"{col}_changed"] = (
            merged[f"{col}_full"] != merged[f"{col}_sens"]
        )
    affected_rows = []
    for (model, task), excluded_list in sorted(affected.items()):
        excluded = sorted(excluded_list)
        sub_flags = flags.loc[
            (flags["model"] == model) & (flags["task"] == task)
        ]
        retained = sorted(set(sub_flags["msg_id"]) - set(excluded))
        row = {
            "model": model,
            "task": task,
            "n_excluded_seeds": int(len(excluded)),
            "n_retained_seeds": int(len(retained)),
            "n_total_seeds": int(sub_flags["msg_id"].nunique()),
            "excluded_seeds": excluded,
            "retained_chains_by_condition": {
                cond: int(
                    sub_flags.loc[
                        (sub_flags["condition"] == cond)
                        & (sub_flags["msg_id"].isin(retained))
                    ].shape[0]
                )
                for cond in CONDITIONS
            },
            "tests": [],
        }
        comp = merged.loc[
            (merged["model"] == model) & (merged["task"] == task)
        ].copy()
        for r in comp.itertuples():
            row["tests"].append(
                {
                    "hypothesis": r.hypothesis,
                    "metric": r.metric,
                    "contrast_full": float(r.contrast_full),
                    "ci_lo_full": float(r.ci_lo_full),
                    "ci_hi_full": float(r.ci_hi_full),
                    "p_bh_full": float(r.p_bh_full),
                    "supported_test_full": bool(r.supported_test_full),
                    "contrast_sensitivity": float(r.contrast_sens),
                    "ci_lo_sensitivity": float(r.ci_lo_sens),
                    "ci_hi_sensitivity": float(r.ci_hi_sens),
                    "p_bh_sensitivity": float(r.p_bh_sens),
                    "supported_test_sensitivity": bool(r.supported_test_sens),
                    "n_seeds_full": int(r.n_seeds_full),
                    "n_seeds_sensitivity": int(r.n_seeds_sens),
                    "supported_test_changed": bool(r.supported_test_changed),
                }
            )
        affected_rows.append(row)

    verdict_comp = full_verdict.merge(
        sens_verdict,
        on=["model", "task", "hypothesis"],
        suffixes=("_full", "_sens"),
    )
    verdict_comp["changed"] = verdict_comp["supported_full"] != verdict_comp["supported_sens"]
    verdict_changes = verdict_comp.loc[verdict_comp["changed"]].to_dict("records")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "method": "complete-case exclusion of seeds with any over-limit final-hop embedding text (>384 tokens) or NLI seed-hop pair (>512 tokens) in any condition of a model-task cell; affected H1-H5 tests rerun with the same paired tests and 32-test BH family per model; H1 and H5 use full-embedding dispersion",
        "limits": {"embedding": EMB_LIMIT, "nli": NLI_LIMIT},
        "tokenizers": {"embedding": EMB_TOKENIZER, "nli": NLI_TOKENIZER},
        "hop": HOP,
        "dialogue_excluded": EXCLUDE_DIA,
        "flag_check": check,
        "audit_overall": audit.get("hop_texts", {}).get("overall", {}),
        "full_sample_support_counts": full_counts,
        "complete_case_support_counts": sens_counts,
        "affected_cells": affected_rows,
        "verdict_changes": verdict_changes,
        "tests": merged.to_dict("records"),
        "status": "exploratory sensitivity analysis",
    }
    out = PUB_DIR / "truncation_sensitivity.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote {DERIVED_ROOT / 'chain_truncation_flags.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

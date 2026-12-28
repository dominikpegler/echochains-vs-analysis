#!/usr/bin/env python3
"""Write the appendix tables for AN-02 and AN-04.

Reads the published JSON summaries of the variance decomposition (AN-02) and
the complete-case truncation sensitivity analysis (AN-04) and writes LaTeX
tables to ``$DATA_DIR/pub/confirmatory/results/``:

    tab_variance_decomposition.tex        condition-level components (48 rows)
    tab_variance_contrasts_vs_direct.tex  seed-cluster bootstrap contrasts
    tab_variance_contrasts_vs_uniform.tex
    tab_truncation_sensitivity.tex        affected cells, exclusions, verdict changes
    tab_truncation_sensitivity_counts.tex full-sample vs complete-case support counts

Usage:
    python scripts/confirmatory/analysis/write_supplementary_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from echochain.utils import get_data_dir  # noqa: E402
from pub_utils.tables import TableSpec, write_table  # noqa: E402

DATA_DIR = Path(get_data_dir())
PUB = DATA_DIR / "pub" / "confirmatory"
OUT = PUB / "results"
OUT.mkdir(parents=True, exist_ok=True)

MODEL = {
    "Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen3-32B": "Qwen3-32B",
    "gemma-4-31b-it": "Gemma-4-31B-it",
    "gpt-6-luna": "GPT-6 Luna",
}
TASK = {
    "paraphrase": "Paraphrase",
    "improve": "Improve",
    "take_inspiration": "Take inspiration",
    "expand+compress": "Expand + compress",
}
COND = {
    "direct": "Direct",
    "uniform_list": "Multi-candidate uniform",
    "vs_weighted": "VS",
}
MODEL_ORDER = ["Llama-3.1-8B", "Qwen3-32B", "gemma-4-31b-it", "gpt-6-luna"]
TASKS = ["paraphrase", "improve", "take_inspiration", "expand+compress"]
COMP = {
    "total": "Total",
    "between": "Between",
    "within": "Within",
    "icc": "ICC",
}


def _fmt_ci(est, lo, hi, digits=3):
    return f"{est:.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def write_variance_tables():
    path = PUB / "variance_decomposition" / "variance_decomposition.json"
    if not path.exists():
        print("skip variance tables: missing", path)
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key, cell in d["cells"].items():
        model, cfg, task, condition = key.split("|")
        rows.append(
            {
                "Model": MODEL.get(model, model),
                "Task": TASK.get(task, task),
                "Condition": COND.get(condition, condition),
                "Total": cell["total"],
                "Between": cell["between"],
                "Within": cell["within"],
                "ICC": cell["icc"],
            }
        )
    df = pd.DataFrame(rows)
    df["_m"] = df["Model"].map({v: i for i, v in enumerate(MODEL.values())})
    df["_t"] = df["Task"].map({v: i for i, v in enumerate(TASK.values())})
    df["_c"] = df["Condition"].map({v: i for i, v in enumerate(COND.values())})
    df = (
        df.sort_values(["_m", "_t", "_c"])
        .drop(columns=["_m", "_t", "_c"])
        .reset_index(drop=True)
    )
    spec = TableSpec(
        caption=(
            "Variance decomposition of final-hop full embeddings (exploratory). "
            "Entries are the mean over the 768 embedding dimensions of the random-intercept "
            "REML mixed-model components: between-seed variance, within-seed "
            "(between-chain) variance, their sum (total), and the intraclass "
            "correlation (ICC, between-seed share of total)."
        ),
        label="tab:variance-decomposition",
        wrap="threeparttable",
        width="2col",
        use_siunitx=True,
        float_fmt="{:.4f}",
        use_index=False,
        fontsize_pt=(7, 8),
        placement="htbp",
    )
    write_table(df, OUT / "tab_variance_decomposition.tex", spec)
    print("wrote tab_variance_decomposition.tex")

    for reference, fname, rlabel in (
        ("direct", "tab_variance_contrasts_vs_direct.tex", "direct prompting"),
        ("uniform_list", "tab_variance_contrasts_vs_uniform.tex", "multi-candidate uniform"),
    ):
        contrasts = [
            c for c in d["contrasts"] if c["reference"] == reference
        ]
        by_cell = {}
        for c in contrasts:
            key = (c["model"], c["task"])
            by_cell.setdefault(key, {})[c["component"]] = c
        table_rows = []
        for model in MODEL_ORDER:
            for task in TASKS:
                cell = by_cell.get((model, task))
                if not cell:
                    continue
                row = {"Model": MODEL[model], "Task": TASK[task]}
                for comp in ("total", "between", "within", "icc"):
                    c = cell[comp]
                    row[COMP[comp]] = _fmt_ci(
                        c["contrast"], c["ci_lo"], c["ci_hi"], digits=3
                    )
                table_rows.append(row)
        df2 = pd.DataFrame(table_rows)
        spec2 = TableSpec(
            caption=(
                f"Variance-decomposition contrasts, VS minus {rlabel} (exploratory). "
                "Each cell is the mean contrast with its paired seed-cluster bootstrap "
                "95\\% interval (1,000 resamples); components are averaged over the 768 "
                "embedding dimensions."
            ),
            label=f"tab:variance-contrasts-{reference.replace('_', '-')}",
            wrap="threeparttable",
            width="2col",
            use_siunitx=False,
            use_index=False,
            fontsize_pt=(6, 7),
            placement="htbp",
        )
        write_table(df2, OUT / fname, spec2)
        print("wrote", fname)


def write_truncation_tables():
    path = PUB / "truncation_sensitivity" / "truncation_sensitivity.json"
    if not path.exists():
        print("skip truncation tables: missing", path)
        return
    d = json.loads(path.read_text(encoding="utf-8"))

    rows = []
    for cell in d["affected_cells"]:
        changed = []
        for v in d["verdict_changes"]:
            if v["model"] == cell["model"] and v["task"] == cell["task"]:
                direction = "lost" if v["supported_full"] and not v["supported_sens"] else "gained"
                changed.append(f"{v['hypothesis']} ({direction})")
        chains = cell["retained_chains_by_condition"]
        rows.append(
            {
                "Model": MODEL.get(cell["model"], cell["model"]),
                "Task": TASK.get(cell["task"], cell["task"]),
                "Excluded seeds": cell["n_excluded_seeds"],
                "Retained seeds": cell["n_retained_seeds"],
                "Retained chains": (
                    f"{chains['direct']}/{chains['uniform_list']}/"
                    f"{chains['vs_weighted']}"
                ),
                "Verdict changes": ", ".join(changed) if changed else "none",
            }
        )
    df = pd.DataFrame(rows)
    spec = TableSpec(
        caption=(
            "Truncation sensitivity: complete-case analysis (exploratory). "
            "A seed is excluded across conditions in a model-task cell when any "
            "accepted chain exceeded the 384-token embedding limit at the final "
            "hop or the 512-token NLI limit for the seed-hop pair. Retained chains "
            "are listed as direct/uniform/VS. Verdict changes compare the same "
            "paired tests and 32-test BH family with and without the excluded seeds."
        ),
        label="tab:truncation-sensitivity",
        wrap="threeparttable",
        width="2col",
        use_siunitx=False,
        use_index=False,
        fontsize_pt=(7, 8),
        placement="htbp",
    )
    write_table(df, OUT / "tab_truncation_sensitivity.tex", spec)
    print("wrote tab_truncation_sensitivity.tex")

    full = d["full_sample_support_counts"]
    sens = d["complete_case_support_counts"]
    counts = pd.DataFrame(
        [
            {
                "Hypothesis": h,
                "Full sample": f"{full[h]}/16",
                "Complete case": f"{sens[h]}/16",
            }
            for h in ["H1", "H2", "H3-abstract", "H3-factual", "H4", "H5"]
        ]
    )
    spec2 = TableSpec(
        caption=(
            "Supported model-by-task combinations in the full sample and in the "
            "complete-case truncation sensitivity analysis. The full-sample column "
            "reproduces the primary verdicts; the complete-case column applies the "
            "per-cell seed exclusions listed in Table~\\ref{tab:truncation-sensitivity}."
        ),
        label="tab:truncation-sensitivity-counts",
        wrap="threeparttable",
        width="2col",
        use_siunitx=False,
        use_index=False,
        fontsize_pt=(8, 9),
        placement="htbp",
    )
    write_table(counts, OUT / "tab_truncation_sensitivity_counts.tex", spec2)
    print("wrote tab_truncation_sensitivity_counts.tex")


def main():
    write_variance_tables()
    write_truncation_tables()


if __name__ == "__main__":
    main()

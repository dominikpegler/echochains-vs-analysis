"""Check the generated confirmatory results tables against the JSON exports.

The results gallery (analysis_03_results_assets.ipynb) writes LaTeX tables to
pub/confirmatory/results/. Those tables are assembled from the descriptives and
hypothesis-test exports, and a relabelled column can silently pair a value with
the wrong condition. This script re-reads each table, maps every column label to
a condition and measure, and compares the printed value with the JSON export.

Run after analysis_01, analysis_02 and analysis_03:

    python scripts/confirmatory/analysis/check_results_tables.py

Exit status 0 means every number matched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# load the repo's .env so the script works from any directory
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from echochain.utils import get_data_dir  # noqa: E402

DATA_DIR = Path(get_data_dir())
DESC = DATA_DIR / "pub" / "confirmatory" / "descriptives" / "metrics_pub.json"
OUT = DATA_DIR / "pub" / "confirmatory" / "results"

COND = {"Direct": "direct", "Uniform": "uniform_list", "VS": "vs_weighted"}
TASK = {
    "Paraphrase": "paraphrase",
    "Improve": "improve",
    "Take inspiration": "take_inspiration",
    "Expand + compress": "expand+compress",
}
MODEL = {
    "Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen3-32B": "Qwen3-32B",
    "gemma-4-31B-it": "gemma-4-31b-it",
    "gpt-6-luna": "gpt-6-luna",
}
CONFIG = {
    "Llama-3.1-8B": "temp0.6_topp0.9",
    "Qwen3-32B": "temp0.7_topp0.8",
    "gemma-4-31b-it": "temp1_topp0.95",
    "gpt-6-luna": "model_default",
}

mp = json.loads(DESC.read_text())
cells = mp["cells"]

errors: list[str] = []
checks = 0


def norm(label: str) -> str:
    return label.strip().strip("{}").replace("$\\to$", "→").replace("\\to", "→")


def rows_of(tex: str) -> tuple[list[str], list[list[str]]]:
    """Return the header and the data rows of the first tabular in TEX."""
    header: list[str] | None = None
    body: list[list[str]] = []
    for line in tex.splitlines():
        s = line.strip()
        if not s or s.startswith("\\") or "&" not in s:
            continue
        cells_ = [c.strip() for c in s.rstrip("\\").split("&")]
        if header is None:
            header = [norm(c) for c in cells_]
            continue
        body.append([norm(c) for c in cells_])
    assert header is not None, "no header row found"
    return header, body


def cell(model: str, task: str, condition: str) -> dict:
    key = f"{model}|{CONFIG[model]}|{task}|{condition}"
    return cells[key]


def compare(table: str, model: str, task: str, column: str, printed: str,
            expected: float, fmt: str) -> None:
    global checks
    checks += 1
    want = format(expected, fmt)
    if printed != want:
        errors.append(
            f"{table} [{model} | {task}] column '{column}': "
            f"printed {printed!r}, expected {want!r}"
        )


def check_sigma() -> None:
    header, body = rows_of((OUT / "tab_results_sigma.tex").read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        vals = {}
        for col, printed in zip(header[2:], row[2:]):
            if col in COND:
                expected = cell(model, task, COND[col])["sigma"]["mean_validated"]
                vals[COND[col]] = expected
                compare("tab_results_sigma.tex", model, task, col, printed, expected, ".4f")
        for col, num, den in (("VS/Direct", "vs_weighted", "direct"),
                              ("VS/Uniform", "vs_weighted", "uniform_list")):
            if col in header:
                compare("tab_results_sigma.tex", model, task, col,
                        row[header.index(col)], vals[num] / vals[den], ".4f")


def check_cosine() -> None:
    header, body = rows_of((OUT / "tab_results_fidelity_cosine.tex").read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        for col, printed in zip(header[2:], row[2:]):
            if col not in COND:
                continue
            expected = cell(model, task, COND[col])["last_hop"]["cosine"]["mean"]
            compare("tab_results_fidelity_cosine.tex", model, task, col, printed,
                    expected, ".3f")


def check_entailment(metric_names=("entail_ab_rate", "entail_ba_rate"),
                     filename="tab_results_fidelity_entailment.tex") -> None:
    measures = {}
    for c in COND:
        measures[f"{c} s→h"] = (COND[c], metric_names[0])
        measures[f"{c} h→s"] = (COND[c], metric_names[1])
    header, body = rows_of((OUT / filename).read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        for col, printed in zip(header[2:], row[2:]):
            if col not in measures:
                continue
            condition, measure = measures[col]
            expected = cell(model, task, condition)["last_hop"][measure]["mean"]
            compare(filename, model, task, col, printed, expected, ".3f")


def check_entailment_probability() -> None:
    check_entailment(
        metric_names=("entail_ab", "entail_ba"),
        filename="tab_results_fidelity_entailment_probability.tex",
    )


def check_drift() -> None:
    measures = {}
    for c in COND:
        measures[f"{c} Abstract"] = (COND[c], "abstract_to_concrete")
        measures[f"{c} Factual"] = (COND[c], "factual_to_narrative")
    header, body = rows_of((OUT / "tab_results_drift.tex").read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        for col, printed in zip(header[2:], row[2:]):
            if col not in measures:
                continue
            condition, axis = measures[col]
            expected = 200.0 * cell(model, task, condition)["mu"]["per_axis"][axis]
            compare("tab_results_drift.tex", model, task, col, printed, expected, ".3f")


def check_drift_other_axes() -> None:
    measures = {}
    for c in COND:
        measures[f"{c} Valence"] = (COND[c], "valence_neg_to_pos")
        measures[f"{c} Tone intensity"] = (COND[c], "tone_neutral_to_intense")
        measures[f"{c} Extremity"] = (COND[c], "moderate_to_extreme")
    header, body = rows_of((OUT / "tab_results_drift_other_axes.tex").read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        for col, printed in zip(header[2:], row[2:]):
            if col not in measures:
                continue
            condition, axis = measures[col]
            expected = 200.0 * cell(model, task, condition)["mu"]["per_axis"][axis]
            compare("tab_results_drift_other_axes.tex", model, task, col, printed, expected, ".3f")


def check_novel() -> None:
    header, body = rows_of((OUT / "tab_results_novel_texts.tex").read_text())
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        for col, printed in zip(header[2:], row[2:]):
            if col not in COND:
                continue
            key = f"{model}|{CONFIG[model]}|{task}|{COND[col]}"
            expected = mp["exploratory"]["novel_texts"][key]["mean"]
            compare("tab_results_novel_texts.tex", model, task, col, printed, expected, ".1f")


def check_coverage() -> None:
    header, body = rows_of((OUT / "tab_results_coverage.tex").read_text())
    coverage_model = {"Llama-3.1-8B-Instruct (BF16)": "Llama-3.1-8B"}
    for row in body:
        model, task = MODEL[row[0]], TASK[row[1]]
        by_cond = {c["Condition"]: c for c in mp["coverage"]
                   if coverage_model.get(c["Model"], c["Model"]) == row[0]
                   and c["Task"] == row[1]}
        expected = {
            "Direct": str(by_cond["Direct"]["Chains"]),
            "Uniform": str(by_cond[next(k for k in by_cond if k not in ("Direct", "VS"))]["Chains"]),
            "VS": str(by_cond["VS"]["Chains"]),
            "Seeds": str(by_cond["Direct"]["Seeds"]),
            "Expected": str(by_cond["Direct"]["Expected chains"]),
        }
        for col, printed in zip(header[2:], row[2:]):
            global checks
            checks += 1
            if col in expected and printed != expected[col]:
                errors.append(f"tab_results_coverage.tex [{row[0]} | {row[1]}] {col}: "
                              f"printed {printed!r}, expected {expected[col]!r}")


def check_length_diagnostics() -> None:
    global checks
    header, body = rows_of((OUT / "tab_results_length_diagnostics.tex").read_text())
    records = mp["diagnostics"]["delta_len"]["top_spikes"]
    by_key = {
        (r["Model"], r["Task"], r["Condition"], int(r["Hop"])): r
        for r in records
    }
    if len(body) != len(records):
        errors.append(
            f"tab_results_length_diagnostics.tex: {len(body)} rows, "
            f"expected {len(records)}"
        )
    float_cols = {"Mean change", "Median change", "Mean ratio", "Median ratio",
                  "Max abs change"}
    int_cols = {"Hop", "Chains over 200", "Chains over 1000"}
    for row in body:
        rec = by_key.get((row[0], row[1], row[2], int(row[3])))
        if rec is None:
            errors.append(
                "tab_results_length_diagnostics.tex: "
                f"no JSON record for {(row[0], row[1], row[2], row[3])}"
            )
            continue
        for col, printed in zip(header[3:], row[3:]):
            if col in float_cols:
                compare("tab_results_length_diagnostics.tex",
                        rec["Model"], rec["Task"], col, printed,
                        rec[col], ".2f")
            elif col in int_cols:
                checks += 1
                want = str(int(rec[col]))
                if printed != want:
                    errors.append(
                        f"tab_results_length_diagnostics.tex "
                        f"[{rec['Model']} | {rec['Task']}] column '{col}': "
                        f"printed {printed!r}, expected {want!r}"
                    )
            else:
                errors.append(
                    f"tab_results_length_diagnostics.tex: "
                    f"unexpected column {col!r}"
                )


def check_power_halfwidths() -> None:
    global checks
    pw = json.loads((DATA_DIR / "pub" / "power_sim_results.json").read_text())
    ht = json.loads(
        (DATA_DIR / "pub" / "confirmatory" / "hypothesis_tests"
         / "hypothesis_tests.json").read_text()
    )
    path = DATA_DIR / "pub" / "tab_power_halfwidths.tex"
    tex = path.read_text()
    header, body = rows_of(tex)
    mapping = {
        "Variance contrast": ("variance_contrast", "variance", ".4f", 1.0),
        "Cosine similarity": ("cosine", "cosine", ".3f", 1.0),
        "Seed-to-hop entailment": ("ent_seed_to_hop", "entail_ab", ".3f", 1.0),
        "Hop-to-seed entailment": ("ent_hop_to_seed", "entail_ba", ".3f", 1.0),
        "Entailment asymmetry": ("ent_asymmetry", "entail_asymmetry", ".3f", 1.0),
        "Drift, abstract-to-concrete": ("drift.abstract", "drift_abstract", ".3f", 200.0),
        "Drift, factual-to-narrative": ("drift.factual", "drift_factual", ".3f", 200.0),
    }

    def get(obj, dotted):
        for key in dotted.split("."):
            obj = obj[key]
        return obj

    if len(body) != len(mapping):
        errors.append(f"tab_power_halfwidths.tex: {len(body)} rows, expected {len(mapping)}")
    for row in body:
        if row[0] not in mapping:
            errors.append(f"tab_power_halfwidths.tex: unexpected row {row[0]!r}")
            continue
        ppath, rpath, fmt, scale = mapping[row[0]]
        for col, printed, expected in (
            ("Planned", row[1], get(pw["halfwidths"], ppath) * scale),
            ("Realized", row[2], ht["prose"]["halfwidths"][rpath] * scale),
        ):
            checks += 1
            want = format(expected, fmt)
            if printed != want:
                errors.append(
                    f"tab_power_halfwidths.tex [{row[0]}] column '{col}': "
                    f"printed {printed!r}, expected {want!r}"
                )


TRUNC = (DATA_DIR / "pub" / "confirmatory" / "truncation_audit"
         / "truncation_audit.json")
TRUNC_MODEL = {
    "GPT-6 Luna": "gpt-6-luna",
    "Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen3-32B": "Qwen3-32B",
    "Gemma-4-31B-it": "gemma-4-31b-it",
}
TRUNC_TASK = {
    "Paraphrase": "paraphrase",
    "Improve": "improve",
    "Take inspiration": "take_inspiration",
    "Expand+compress": "expand+compress",
}


def check_truncation() -> None:
    ta = json.loads(TRUNC.read_text())
    by_key = {(c["model"], c["task"], c["condition"]): c
              for c in ta["by_cell"]}
    header, body = rows_of((OUT / "tab_truncation_audit.tex").read_text())
    col_fields = {
        "Hop texts": "share_over",
        "Final hop": "share_final_over",
        "Seed-hop pairs": "nli_share",
    }
    for row in body:
        model = TRUNC_MODEL[row[0]]
        task = TRUNC_TASK[row[1]]
        c = by_key[(model, task, "direct")]
        for col, printed in zip(header[2:], row[2:]):
            compare("tab_truncation_audit.tex", model, task, col, printed,
                    100.0 * c[col_fields[col]], ".1f")


def main() -> int:
    for check in (check_sigma, check_cosine, check_entailment,
                  check_entailment_probability, check_drift,
                  check_drift_other_axes, check_novel, check_coverage, check_truncation,
                  check_length_diagnostics, check_power_halfwidths):
        check()
    if errors:
        print(f"{len(errors)} mismatch(es) in {checks} checks:")
        for e in errors:
            print("  " + e)
        return 1
    print(f"all {checks} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

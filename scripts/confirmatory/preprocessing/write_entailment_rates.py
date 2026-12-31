#!/usr/bin/env python3
"""Preprocessing: confirmatory final-hop NLI entailment rates.

The preregistered confirmatory exports stored only the entailment-class
probability of ``microsoft/deberta-large-mnli`` at every hop. The revised
primary fidelity measure uses argmax entailment rates at the final hop, so the
NLI model is rerun on the stored seed-hop pairs in both directions.

For every accepted chain (highest complete replicate per seed x chain, with
dialogue seeds excluded by default) this script writes one wide row with the
argmax label and all three class probabilities for both directions:

    entailment_rates.parquet
    entailment_rates.meta.json

under

    $DATA_DIR/data/confirmatory/derived/entailment_rates/<model>/<config>/<task>/<condition>/

Cells are skipped when their candidate log manifest and the script/version
settings match the sidecar, so the script is safe to rerun after interruption.
A merged export (``entailment_rates_all.parquet``) and a coverage summary are
rebuilt after each run.

The script uses CUDA when available (fp16, as in the frozen preprocessing) and
falls back to float32 CPU so small checks can be run locally. ``--dry-run``
needs neither a GPU nor the model.

Usage:
    python scripts/confirmatory/preprocessing/write_entailment_rates.py --dry-run
    python scripts/confirmatory/preprocessing/write_entailment_rates.py
    python scripts/confirmatory/preprocessing/write_entailment_rates.py --force
    python scripts/confirmatory/preprocessing/write_entailment_rates.py --all-hops

With ``--all-hops`` the script scores seed-hop pairs at every hop 1..200
instead of only the final hop and writes to the parallel
``derived/entailment_rate_trajectories/`` tree
(``entailment_rate_trajectories.parquet`` / ``_all.parquet``), leaving the
final-hop outputs untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import write_stats_confirmatory as W  # noqa: E402

# Anchor the .env lookup at the repo root, as in write_stats_confirmatory.py.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

NLI_MODEL = "microsoft/deberta-large-mnli"
NLI_MAX_LENGTH = 512
ENTAILMENT_VERSION = "1"
TRAJECTORY_VERSION = "1"
DEFAULT_BATCH_SIZE = 16
DEFAULT_SEEDS_FILE = W.default_seeds_file()

CANONICAL_LABELS = {
    "entail": "entailment",
    "neutral": "neutral",
    "contradict": "contradiction",
}

RATE_COLUMNS = [
    "model",
    "config",
    "task",
    "condition",
    "msg_id",
    "chain",
    "rep",
    "hop",
    "label_ab",
    "entail_ab",
    "p_entail_ab",
    "p_neutral_ab",
    "p_contradict_ab",
    "label_ba",
    "entail_ba",
    "p_entail_ba",
    "p_neutral_ba",
    "p_contradict_ba",
]


# ---------------------------------------------------------------------------
# Paths and manifests
# ---------------------------------------------------------------------------


def output_stem(all_hops: bool) -> str:
    return "entailment_rate_trajectories" if all_hops else "entailment_rates"


def get_paths(all_hops: bool = False):
    from echochain.utils import get_data_dir

    data_dir = Path(get_data_dir())
    return (
        data_dir / "data" / "confirmatory" / "logs",
        data_dir / "data" / "confirmatory" / "derived" / output_stem(all_hops),
    )


def load_seed_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"seeds file not found: {path}")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def keep_seeds(seeds_df: pd.DataFrame, exclude_dialogue: bool) -> set[str]:
    if exclude_dialogue and "genre" in seeds_df.columns:
        seeds_df = seeds_df.loc[seeds_df["genre"] != "dialogue"]
    return set(seeds_df["seed_id"])


def expected_seeds_for_task(
    seeds_df: pd.DataFrame, task: str, exclude_dialogue: bool
) -> int:
    sub = seeds_df
    band = W.TASK_BAND.get(task)
    if band is not None and "band" in sub.columns:
        sub = sub.loc[sub["band"] == band]
    if exclude_dialogue and "genre" in sub.columns:
        sub = sub.loc[sub["genre"] != "dialogue"]
    return int(len(sub))


# ---------------------------------------------------------------------------
# Discovery and cell bookkeeping
# ---------------------------------------------------------------------------


def _source_stamp(path: Path, logs_root: Path) -> dict:
    st = path.stat()
    return {
        "path": path.relative_to(logs_root).as_posix(),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def derive_cell_config(cell_candidates: list[dict]) -> str:
    """Decode the config from a single log in the cell."""
    for cand in cell_candidates:
        try:
            chain = json.loads(cand["path"].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(chain, list) and chain:
            return W.derive_config(chain)
    return "unreadable"


def build_plan(logs_root: Path, derived_root: Path, keep: set[str]):
    """Group candidate logs by cell and seed x chain without reading all logs."""
    plan = {}
    for model, task, condition, logs_dir in W.discover_cells(logs_root):
        pairs: dict[tuple[str, int], list[dict]] = {}
        for path in W.discover_logs(logs_dir):
            parsed = W.parse_name(path)
            if parsed is None:
                print(f"warning: unparsable chain log name: {path}")
                continue
            if parsed["seed"] not in keep:
                continue
            stamp = _source_stamp(path, logs_root)
            pairs.setdefault((parsed["seed"], parsed["chain"]), []).append(
                {**stamp, "path": path, "parsed": parsed}
            )

        if not pairs:
            continue
        for cands in pairs.values():
            cands.sort(key=lambda c: c["parsed"]["rep"], reverse=True)

        all_candidates = [c for cands in pairs.values() for c in cands]
        config = derive_cell_config(all_candidates)
        cell_dir = derived_root / model / config / task / condition
        plan[(model, config, task, condition)] = {
            "model": model,
            "config": config,
            "task": task,
            "condition": condition,
            "logs_dir": logs_dir,
            "cell_dir": cell_dir,
            "pairs": pairs,
            "candidates": sorted(
                (
                    {
                        "path": c["path"].relative_to(logs_root).as_posix(),
                        "size": c["size"],
                        "mtime_ns": c["mtime_ns"],
                    }
                    for c in all_candidates
                ),
                key=lambda x: x["path"],
            ),
        }
    return plan


def cell_signature(cell: dict) -> list[dict]:
    return cell["candidates"]


def is_current(
    cell: dict,
    *,
    exclude_dialogue: bool,
    nli_model: str,
    max_length: int,
    all_hops: bool = False,
) -> tuple[bool, str]:
    stem = output_stem(all_hops)
    parquet_path = cell["cell_dir"] / f"{stem}.parquet"
    meta_path = cell["cell_dir"] / f"{stem}.meta.json"
    if not parquet_path.exists() or not meta_path.exists():
        return False, "missing parquet or meta"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "unreadable meta"
    expected_version = TRAJECTORY_VERSION if all_hops else ENTAILMENT_VERSION
    if meta.get("version") != expected_version:
        return False, f"version {meta.get('version')} != {expected_version}"
    if bool(meta.get("all_hops", False)) != bool(all_hops):
        return False, "scoring mode changed"
    if meta.get("nli_model") != nli_model:
        return False, "NLI model changed"
    if int(meta.get("nli_max_length", -1)) != int(max_length):
        return False, "NLI max length changed"
    if bool(meta.get("dialogue_excluded")) != bool(exclude_dialogue):
        return False, "dialogue filter changed"
    if meta.get("candidates") != cell_signature(cell):
        return False, "source logs changed"
    return True, ""


# ---------------------------------------------------------------------------
# Model and scoring
# ---------------------------------------------------------------------------


def load_nli(device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        print("warning: CUDA requested but unavailable; using CPU float32")
        device = "cpu"
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    if device == "cuda":
        model = model.half()
    model.to(device)
    model.eval()

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    class_idx = {}
    for idx, name in id2label.items():
        lname = name.lower()
        for key, canonical in CANONICAL_LABELS.items():
            if canonical == "entailment" and "entail" in lname:
                class_idx["entail"] = idx
            elif canonical == "neutral" and "neutral" in lname:
                class_idx["neutral"] = idx
            elif canonical == "contradiction" and "contradict" in lname:
                class_idx["contradict"] = idx
    if set(class_idx) != {"entail", "neutral", "contradict"}:
        raise ValueError(f"unexpected NLI label mapping: {id2label}")
    return model, tok, device, id2label, class_idx


@torch.inference_mode()
def score_pairs(pairs, model, tok, device, max_length, batch_size):
    """Score (premise, hypothesis) pairs and return canonical probabilities."""
    probs_out = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        premises = [p for p, _ in batch]
        hypotheses = [h for _, h in batch]
        enc = tok(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        # Match the frozen preprocessing path: softmax in the model dtype,
        # then convert to float for storage.
        probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
        probs_out.append(probs)
    return np.vstack(probs_out) if probs_out else np.zeros((0, 3), dtype=float)


def canonical_label(name: str) -> str:
    lname = name.lower()
    if "entail" in lname:
        return "entailment"
    if "neutral" in lname:
        return "neutral"
    if "contradict" in lname:
        return "contradiction"
    raise ValueError(f"unknown NLI label: {name}")


def select_accepted_records(cell: dict, logs_root: Path, all_hops: bool = False):
    """Read candidate logs and keep the highest complete replicate per pair."""
    records = []
    accepted_sources = []
    skipped = []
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
        accepted_sources.append(
            {
                "path": cand["path"].relative_to(logs_root).as_posix(),
                "msg_id": seed,
                "chain": int(chain_idx),
                "rep": int(cand["parsed"]["rep"]),
                "size": int(cand["size"]),
                "mtime_ns": int(cand["mtime_ns"]),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        rec = {
            "msg_id": seed,
            "chain": int(chain_idx),
            "rep": int(cand["parsed"]["rep"]),
            "seed_text": chain[0]["text"],
        }
        if all_hops:
            rec["hop_texts"] = [
                chain[hop]["text"] for hop in range(1, int(W.HOPS) + 1)
            ]
        else:
            rec["hop_text"] = chain[W.HOPS]["text"]
        records.append(rec)
    return records, accepted_sources, skipped


def compute_cell(
    cell: dict,
    logs_root: Path,
    model,
    tok,
    device,
    id2label,
    class_idx,
    max_length: int,
    batch_size: int,
    all_hops: bool = False,
):
    records, accepted_sources, skipped = select_accepted_records(
        cell, logs_root, all_hops=all_hops
    )
    for name, problem in skipped:
        print(f"  skip {name}: {problem}")

    hops = list(range(1, int(W.HOPS) + 1)) if all_hops else [int(W.HOPS)]
    pairs = []
    for rec in records:
        for hop in hops:
            hop_text = rec["hop_texts"][hop - 1] if all_hops else rec["hop_text"]
            pairs.append((rec["seed_text"], hop_text))  # ab: seed -> hop
            pairs.append((hop_text, rec["seed_text"]))  # ba: hop -> seed

    probs = score_pairs(pairs, model, tok, device, max_length, batch_size)
    rows = []
    k = 0
    for rec in records:
        for hop in hops:
            p_ab = probs[k]
            p_ba = probs[k + 1]
            k += 2
            label_ab = canonical_label(id2label[int(np.argmax(p_ab))])
            label_ba = canonical_label(id2label[int(np.argmax(p_ba))])
            rows.append(
                {
                    "model": cell["model"],
                    "config": cell["config"],
                    "task": cell["task"],
                    "condition": cell["condition"],
                    "msg_id": rec["msg_id"],
                    "chain": rec["chain"],
                    "rep": rec["rep"],
                    "hop": int(hop),
                    "label_ab": label_ab,
                    "entail_ab": int(label_ab == "entailment"),
                    "p_entail_ab": float(p_ab[class_idx["entail"]]),
                    "p_neutral_ab": float(p_ab[class_idx["neutral"]]),
                    "p_contradict_ab": float(p_ab[class_idx["contradict"]]),
                    "label_ba": label_ba,
                    "entail_ba": int(label_ba == "entailment"),
                    "p_entail_ba": float(p_ba[class_idx["entail"]]),
                    "p_neutral_ba": float(p_ba[class_idx["neutral"]]),
                    "p_contradict_ba": float(p_ba[class_idx["contradict"]]),
                }
            )
    if rows:
        sort_cols = ["msg_id", "chain"] + (["hop"] if all_hops else [])
        df = pd.DataFrame(rows).sort_values(sort_cols).reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=RATE_COLUMNS)
    return df, accepted_sources, skipped


# ---------------------------------------------------------------------------
# Global export
# ---------------------------------------------------------------------------


def rebuild_global_export(
    derived_root: Path,
    seeds_df: pd.DataFrame,
    exclude_dialogue: bool,
    all_hops: bool = False,
):
    stem = output_stem(all_hops)
    cell_parquet_files = sorted(derived_root.glob(f"*/*/*/*/{stem}.parquet"))
    cell_meta_files = sorted(derived_root.glob(f"*/*/*/*/{stem}.meta.json"))

    if cell_parquet_files:
        frames = [pd.read_parquet(p) for p in cell_parquet_files]
        merged = pd.concat(frames, ignore_index=True)
        sort_cols = ["model", "task", "condition", "msg_id", "chain"] + (
            ["hop"] if all_hops else []
        )
        merged = merged.sort_values(sort_cols).reset_index(drop=True)
        W.atomic_write_parquet(merged, derived_root / f"{stem}_all.parquet")
    else:
        merged = pd.DataFrame(columns=RATE_COLUMNS)

    cells = []
    max_lengths = set()
    for meta_path in cell_meta_files:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        max_length = int(meta.get("nli_max_length", NLI_MAX_LENGTH))
        max_lengths.add(max_length)
        parquet_path = meta_path.with_name(f"{stem}.parquet")
        cell_df = pd.read_parquet(parquet_path) if parquet_path.exists() else None
        if cell_df is not None and all_hops:
            n_chains = int(
                cell_df[["msg_id", "chain"]].drop_duplicates().shape[0]
            )
        else:
            n_chains = int(len(cell_df)) if cell_df is not None else 0
        expected = expected_seeds_for_task(
            seeds_df, meta["task"], bool(meta.get("dialogue_excluded"))
        )
        cells.append(
            {
                "model": meta["model"],
                "config": meta["config"],
                "task": meta["task"],
                "condition": meta["condition"],
                "n_chains": n_chains,
                "expected_chains": expected * W.CHAINS_PER_SEED,
                "n_seeds": int(cell_df["msg_id"].nunique()) if cell_df is not None else 0,
                "nli_max_length": max_length,
                "generated_at": meta.get("generated_at"),
            }
        )

    sorted_max_lengths = sorted(max_lengths)
    if all_hops:
        total_chains = (
            int(
                merged[["model", "task", "condition", "msg_id", "chain"]]
                .drop_duplicates()
                .shape[0]
            )
            if len(merged)
            else 0
        )
    else:
        total_chains = int(len(merged))
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "version": TRAJECTORY_VERSION if all_hops else ENTAILMENT_VERSION,
        "nli_model": NLI_MODEL,
        "nli_max_length": (
            sorted_max_lengths[0] if len(sorted_max_lengths) == 1 else None
        ),
        "nli_max_lengths": sorted_max_lengths,
        "dialogue_excluded": bool(exclude_dialogue),
        "n_cells": len(cells),
        "total_chains": total_chains,
        "cells": sorted(
            cells,
            key=lambda c: (c["model"], c["task"], c["condition"]),
        ),
    }
    if all_hops:
        payload["all_hops"] = True
        payload["n_hops"] = int(merged["hop"].nunique()) if len(merged) else 0
        payload["total_rows"] = int(len(merged))
    W.atomic_write_text(
        derived_root / "coverage.json",
        json.dumps(payload, indent=2, ensure_ascii=False),
    )
    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute every cell")
    ap.add_argument(
        "--all-hops",
        action="store_true",
        help="score every hop 1..200 (trajectories) in a separate derived tree",
    )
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
        help="inference device (default: CUDA if available, else CPU float32)",
    )
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-length", type=int, default=NLI_MAX_LENGTH)
    args = ap.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.max_length <= 0:
        raise SystemExit("--max-length must be positive")

    seeds_path = args.seeds_file or DEFAULT_SEEDS_FILE
    seeds_df = load_seed_manifest(seeds_path)
    exclude_dialogue = not args.include_dialogue
    keep = keep_seeds(seeds_df, exclude_dialogue)

    all_hops = bool(args.all_hops)
    logs_root, derived_root = get_paths(all_hops=all_hops)
    if not logs_root.is_dir():
        print(f"no confirmatory logs under {logs_root}")
        return 0

    t0 = datetime.now(UTC)
    plan = build_plan(logs_root, derived_root, keep)
    if not plan:
        print(f"no accepted-seed chain logs under {logs_root}")
        return 0

    max_length = int(args.max_length)
    pending = {}
    for key, cell in sorted(plan.items()):
        current, reason = is_current(
            cell,
            exclude_dialogue=exclude_dialogue,
            nli_model=NLI_MODEL,
            max_length=max_length,
            all_hops=all_hops,
        )
        if args.force or not current:
            pending[key] = cell
        n_chains = sum(len(cands) for cands in cell["pairs"].values())
        status = "current" if current and not args.force else (f"pending: {reason}" if not current else "pending: --force")
        print(
            f"{cell['model']} / {cell['config']} / {cell['task']} / "
            f"{cell['condition']}: {len(cell['pairs'])} seed-chain pairs, "
            f"{n_chains} log(s) [{status}]"
        )

    total_pairs = sum(len(c["pairs"]) for c in pending.values())
    mode = "all hops 1..200" if all_hops else f"final hop {W.HOPS}"
    print(
        f"\n{len(pending)} pending cell(s), up to {total_pairs} seed-chain pair(s) "
        f"to score ({mode})"
    )
    if args.dry_run:
        return 0

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if pending:
        print(f"\nloading NLI model on {device} ...")
        model, tok, device, id2label, class_idx = load_nli(device)
        max_length = min(
            max_length, int(getattr(model.config, "max_position_embeddings", NLI_MAX_LENGTH))
        )
        if args.max_length != max_length:
            print(f"using max_length={max_length} (model limit)")
        print(f"model loaded in {(datetime.now(UTC) - t0).total_seconds():.1f}s")

        for key in sorted(pending):
            cell = pending[key]
            print(
                f"\nscoring {cell['model']} / {cell['config']} / "
                f"{cell['task']} / {cell['condition']} ...",
                flush=True,
            )
            df, accepted_sources, _ = compute_cell(
                cell,
                logs_root,
                model,
                tok,
                device,
                id2label,
                class_idx,
                max_length,
                args.batch_size,
                all_hops=all_hops,
            )
            cell_dir = cell["cell_dir"]
            cell_dir.mkdir(parents=True, exist_ok=True)
            stem = output_stem(all_hops)
            parquet_path = cell_dir / f"{stem}.parquet"
            meta_path = cell_dir / f"{stem}.meta.json"
            W.atomic_write_parquet(df, parquet_path)
            expected = expected_seeds_for_task(seeds_df, cell["task"], exclude_dialogue)
            if all_hops:
                n_chains = int(
                    df[["msg_id", "chain"]].drop_duplicates().shape[0]
                )
            else:
                n_chains = int(len(df))
            W.atomic_write_text(
                meta_path,
                json.dumps(
                    {
                        "version": TRAJECTORY_VERSION if all_hops else ENTAILMENT_VERSION,
                        "all_hops": all_hops,
                        "nli_model": NLI_MODEL,
                        "nli_max_length": max_length,
                        "device": device,
                        "dialogue_excluded": exclude_dialogue,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "model": cell["model"],
                        "config": cell["config"],
                        "task": cell["task"],
                        "condition": cell["condition"],
                        "n_chains": n_chains,
                        "n_rows": int(len(df)),
                        "n_seeds": int(df["msg_id"].nunique()) if len(df) else 0,
                        "expected": {
                            "seeds": expected,
                            "chains_per_seed": W.CHAINS_PER_SEED,
                            "chains": expected * W.CHAINS_PER_SEED,
                        },
                        "candidates": cell_signature(cell),
                        "accepted_sources": accepted_sources,
                    },
                    indent=2,
                ),
            )
            print(f"  wrote {parquet_path} ({len(df)} rows)")

    derived_root.mkdir(parents=True, exist_ok=True)
    merged = rebuild_global_export(
        derived_root, seeds_df, exclude_dialogue, all_hops=all_hops
    )
    elapsed = (datetime.now(UTC) - t0).total_seconds()
    print(f"\nmerged {len(merged)} rows; total elapsed {elapsed / 60:.1f} min")
    print(f"derived root: {derived_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

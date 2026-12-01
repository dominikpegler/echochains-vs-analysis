#!/usr/bin/env python
"""Inject one repaired response for the next failing hop of a chain.

Generalizes ``chain_repair_llama.py`` (which handled hop 1 only).  The target
is the Llama-3.1-8B chain that keeps failing on unescaped ASCII double quotes
in the joint-list JSON: ``take_inspiration / uniform_list``, seed
``VS_S_FIC_017``, chain 1, replicate 0.

The script reads the current base ``FAILED_MSG_<seed>_chain_<chain>.json``
record, checks that it failed at the requested hop, takes the input text for
that hop from the ``hop_log`` entry at ``hop - 1``, recomputes the cache key
for ``hop_id = hop`` and replicate 0, validates the repaired JSON, and on
``--apply`` appends the cache record and archives the failed record as
``.json.hop<N>.original``.  The hop-1 script already used ``.json.original``,
so the hop labels keep the provenance unambiguous.

The run loop is:

    python scripts/tmp/chain_repair_llama_hop.py --hop 2 \
        --repaired-file /tmp/hop2_repaired.json
    python scripts/tmp/chain_repair_llama_hop.py --hop 2 \
        --repaired-file /tmp/hop2_repaired.json --apply
    sbatch --account=p201444 --time=08:00:00 \
        scripts/tmp/resume_one_cell_llama.sh

If the chain fails again, repeat with the new ``failed_hop`` and a freshly
repaired response.  Every patched hop is a manual intervention and belongs in
the disclosure.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "confirmatory"))

import generate_chains_confirmatory as g  # noqa: E402

MODEL = "Llama-3.1-8B"
TASK = "take_inspiration"
CONDITION = "uniform_list"
STAGE = "take_inspiration"
DECODING = {"temperature": 0.6, "top_p": 0.9}
SEED_ID = "VS_S_FIC_017"
REPLICATE = 0
K = 5


def fail(message: str) -> None:
    print(f"ABORT: {message}", file=sys.stderr)
    sys.exit(1)


def load_cache(path: Path) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            record = json.loads(line)
            entries[record["key"]] = record
    return entries


def print_resume() -> None:
    print()
    print("resume the single cell with:")
    print(f"  cd {REPO}")
    print("  sbatch --account=p201444 --time=08:00:00 "
          "scripts/tmp/resume_one_cell_llama.sh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hop", type=int, required=True,
                        help="failing hop to repair (from the base record)")
    parser.add_argument("--repaired-file", type=Path, required=True,
                        help="file holding the repaired JSON response; "
                             "use '-' to read it from stdin")
    parser.add_argument("--chain", type=int, default=1)
    parser.add_argument("--expect-key", default=None,
                        help="optional expected cache key; abort on mismatch")
    parser.add_argument("--apply", action="store_true",
                        help="append the cache record and archive the failed "
                             "record; without this flag only print the plan")
    parser.add_argument("--resume-cmd", action="store_true",
                        help="print the one-cell sbatch command")
    args = parser.parse_args()

    if args.hop < 1:
        fail("--hop must be >= 1")
    if str(args.repaired_file) == "-":
        raw = sys.stdin.read()
    else:
        if not args.repaired_file.exists():
            fail(f"repaired file does not exist: {args.repaired_file}")
        raw = args.repaired_file.read_text(encoding="utf-8")

    data_dir = g.get_data_dir()
    out_dir = g.cell_out_dir(
        data_dir / "data" / "confirmatory" / "logs",
        MODEL, TASK, CONDITION)
    cache_path = g.cache_file(
        data_dir / "data" / "confirmatory" / "cache",
        "openai_compatible", MODEL, TASK, CONDITION)
    failed_path = out_dir / (
        f"FAILED_MSG_{SEED_ID}_chain_{args.chain:03d}.json")
    archive = failed_path.with_name(
        failed_path.name + (".original" if args.hop == 1
                            else f".hop{args.hop}.original"))
    if not failed_path.exists():
        if archive.exists():
            print(f"already applied: {failed_path.name} is archived as "
                  f"{archive.name}")
            if args.resume_cmd:
                print_resume()
            return
        fail(f"base failed record not found: {failed_path}\n"
             "the chain may already be repaired or completed")

    record = json.loads(failed_path.read_text(encoding="utf-8"))
    checks = {
        "model": MODEL,
        "task": TASK,
        "condition": CONDITION,
        "replicate": REPLICATE,
        "failed_stage": STAGE,
        "failed_hop": args.hop,
    }
    for field, expected in checks.items():
        if record.get(field) != expected:
            fail(f"{failed_path.name}: {field}={record.get(field)!r}, "
                 f"expected {expected!r}")

    hop_log = record.get("hop_log") or []
    previous = next(
        (entry for entry in hop_log if entry.get("hop") == args.hop - 1),
        None)
    if previous is None:
        fail(f"{failed_path.name}: hop_log has no entry for hop "
             f"{args.hop - 1}; cannot recover the input text")
    text_in = previous["text"]

    try:
        repaired = json.loads(raw)
    except json.JSONDecodeError as exc:
        fail(f"repaired response is not valid JSON: {exc}")
    candidates = repaired.get("new_texts")
    if not isinstance(candidates, list) or len(candidates) != K:
        fail(f"repaired JSON must hold exactly {K} new_texts")
    if not all(isinstance(item.get("text"), str) and item["text"].strip()
               for item in candidates):
        fail("repaired JSON has an empty or non-string candidate")

    messages = g.stage_messages(TASK, CONDITION, STAGE, 0, K, text_in)
    random_seed = g.make_seed(
        MODEL, TASK, CONDITION, 0, SEED_ID, args.chain, args.hop, REPLICATE)
    key = g.cache_key(
        "openai_compatible", MODEL, messages, DECODING, random_seed)
    if args.expect_key is not None and key != args.expect_key:
        fail(f"cache key differs from --expect-key\n"
             f"  expected {args.expect_key}\n  computed {key}")

    if archive.exists():
        fail(f"archive target already exists: {archive.name}")

    entries = load_cache(cache_path)
    existing = entries.get(key)
    already_injected = existing is not None
    if already_injected and existing.get("text") != raw:
        fail("cache already holds a different response for this key; "
             "refusing to overwrite")

    selection = random.Random(random_seed).randrange(len(candidates))
    print(f"repo:        {REPO}")
    print(f"data dir:    {data_dir}")
    print(f"record:      {failed_path.name}")
    print(f"failure:     replicate {record.get('replicate')}, "
          f"hop {record.get('failed_hop')}, {record.get('error')}")
    print(f"input:       hop {args.hop - 1} text = {text_in!r}")
    print(f"random seed: {random_seed}")
    print(f"cache key:   {key}")
    print(f"archive:     {failed_path.name} -> {archive.name}")
    print(f"cache:       " + ("already present with the repaired text"
                              if already_injected
                              else "absent; will append"))
    print(f"candidates ({len(candidates)}):")
    for index, item in enumerate(candidates):
        marker = "  <-- selected" if index == selection else ""
        print(f"  [{index}] {item['text']}{marker}")
    print()

    if not args.apply:
        print("dry run: nothing written. rerun with --apply.")
    else:
        if not already_injected:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    {"key": key, "text": raw,
                     "model_version": MODEL, "usage": {}},
                    ensure_ascii=False) + "\n")
            print(f"appended cache record for hop {args.hop}")
        failed_path.rename(archive)
        print(f"archived {failed_path.name} -> {archive.name}")
        print("apply complete.")

    if args.resume_cmd:
        print_resume()


if __name__ == "__main__":
    main()

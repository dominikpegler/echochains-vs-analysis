#!/usr/bin/env python
"""One-off hop-1 response repair for two Llama-3.1-8B chains.

Target: take_inspiration / uniform_list, seed VS_S_FIC_017, chains 1 and 2.

The model produced its five candidates as JSON with unescaped ASCII double
quotes inside the ``text`` values.  Every attempt at replicate 0 is
byte-identical and malformed, and five further replicates failed the same
way, so the registered same-seed retry cannot recover the chains.  This
script injects the hand-escaped JSON under the replicate-0 cache keys, then
renames the chain's FAILED_MSG_* records so neither the plain resume guard nor
the job runner's --rerun-failed tail can act on them.

Why replicate 0: the injected response is the repaired text of the original
failure, so the per-call random seed recorded in the hop log is the one that
produced it.  Injecting under a later replicate would pair one replicate's
text with another replicate's seed.

The repair is deliberately narrow: only the inner ASCII quotes are escaped
(and, for chain 2, the missing closing quote is restored).  Curly quotes,
apostrophes, and all wording are left exactly as the model produced them.

Run the dry run first (default), inspect the printed candidates and the
rename manifest, then rerun with --apply:

    python scripts/tmp/chain_repair_llama.py
    python scripts/tmp/chain_repair_llama.py --apply

After --apply, resubmit the Llama job (short wall time) from the cluster.
The registered stop rule applies: if either repaired chain now fails at
hop 2, a one-hop injection does not carry the chain; stop and accept the
two missing chains instead of patching hop by hop.

This is the quote-patching class the 2026-11-19 deviation entry marked NOT
ADOPTED.  If a repaired chain completes, it must be disclosed in the pending
OSF update and in the paper's F8 deviations list, with the raw attempts kept
in the renamed .json.original records.
"""

from __future__ import annotations

import argparse
import json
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

# Keys recomputed with the current checkout; the script aborts if the cluster
# checkout produces different ones (a template or cache-key change).
EXPECTED_KEYS = {
    1: "99f9524d522b76b7cde9c57cb6b7038e818f080d3dfab17b952203469a69cf0e",
    2: "c533e72ffd2edce7712aafd92b407069baeb32e56c4050c13f76becaf690fce3",
}

# Repaired replicate-0 responses.  Chain 1 only needs the inner quotes of
# candidate 1 escaped; the other candidates use curly quotes.  Chain 2's five
# candidates are missing their closing ASCII quote and need the inner quotes
# escaped.
REPAIRED = {
    1: r'''{
  "new_texts": [
    {"text": "Who's there? \"Hark, 'tis Hamlet!\" I nearly tumbled to the ground!"},
    {"text": "Who is it?” “It’s Sherlock Holmes!” Good heavens, I stumbled backward in surprise!"},
    {"text": "Who's calling?” “It’s my best friend, Alex!” By gum, I nearly fell off my chair!"},
    {"text": "Who's at the door?” “It’s my long-lost cousin, Jack!” Goodness gracious, I almost fainted!"},
    {"text": "Who is it?” “It’s my favorite author, J.K. Rowling!” I was so startled, I jumped out of my seat!"}
  ]
}''',
    2: r'''{
  "new_texts": [
    {"text": "Who's there? \"It's my long-lost cousin!\" By gosh, I most slumped through the floor!"},
    {"text": "What's the password? \"It's 'Sunny Day'!\" By jinks, I most slumped through the door!"},
    {"text": "Who's at the door? \"It's my best friend, Huckleberry Finn!\" By my stars, I most slumped through the floor!"},
    {"text": "What's going on? \"It's a surprise party for Jim!\" By jiminy, I most slumped through the room!"},
    {"text": "Who's that I hear? \"It's Becky Thatcher, and she's here to see you!\" By gee whiz, I most slumped through the floor!"}
  ]
}''',
}


def fail(message: str) -> None:
    print(f"ABORT: {message}", file=sys.stderr)
    sys.exit(1)


def load_cache_keys(path: Path) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            record = json.loads(line)
            entries[record["key"]] = record
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply", action="store_true",
        help="write the cache records and rename the FAILED_MSG_* records; "
             "without this flag the script only prints what it would do")
    parser.add_argument(
        "--resume-cmd", action="store_true",
        help="print the sbatch command to run after --apply")
    args = parser.parse_args()

    data_dir = g.get_data_dir()
    seeds_path = g.default_seeds_file()
    if not seeds_path.exists():
        fail(f"seed file does not exist: {seeds_path}")
    seed = next(
        (record for record in map(json.loads, seeds_path.open(encoding="utf-8"))
         if record.get("seed_id") == SEED_ID),
        None)
    if seed is None:
        fail(f"seed {SEED_ID!r} not found in {seeds_path}")

    out_dir = g.cell_out_dir(
        data_dir / "data" / "confirmatory" / "logs",
        MODEL, TASK, CONDITION)
    cache_path = g.cache_file(
        data_dir / "data" / "confirmatory" / "cache",
        "openai_compatible", MODEL, TASK, CONDITION)
    cache_entries = load_cache_keys(cache_path)

    print(f"repo:       {REPO}")
    print(f"data dir:   {data_dir}")
    print(f"seed:       {SEED_ID} ({seed.get('band')}/{seed.get('genre')})")
    print(f"seed text:  {seed['text']!r}")
    print(f"cell:       {TASK}/{CONDITION}  model={MODEL}  replicate={REPLICATE}")
    print(f"cache:      {cache_path}")
    print()

    messages = g.stage_messages(TASK, CONDITION, STAGE, 0, K, seed["text"])
    to_write: list[tuple[int, str, str]] = []
    for chain, raw in REPAIRED.items():
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            fail(f"chain {chain}: repaired text is not valid JSON: {exc}")
        candidates = obj.get("new_texts")
        if not isinstance(candidates, list) or len(candidates) != K:
            fail(f"chain {chain}: repaired JSON must hold {K} new_texts")
        if not all(isinstance(item.get("text"), str) and item["text"].strip()
                   for item in candidates):
            fail(f"chain {chain}: repaired JSON has an empty candidate")
        random_seed = g.make_seed(
            MODEL, TASK, CONDITION, 0, SEED_ID, chain, 1, REPLICATE)
        key = g.cache_key(
            "openai_compatible", MODEL, messages, DECODING, random_seed)
        if key != EXPECTED_KEYS[chain]:
            fail(
                f"chain {chain}: cache key differs from the expected value\n"
                f"  expected {EXPECTED_KEYS[chain]}\n"
                f"  computed {key}\n"
                "  the checkout's prompts or cache-key code differ from the "
                "run that produced the failures; do not inject")
        existing = cache_entries.get(key)
        if existing is not None:
            if existing.get("text") != raw:
                fail(f"chain {chain}: cache already holds a different "
                     f"response for this key; refusing to overwrite")
            print(f"chain {chain}: key {key} already present with the "
                  f"repaired text")
        else:
            print(f"chain {chain}: key {key} absent; will append")
            to_write.append((chain, key, raw))
        print(f"  candidates ({len(candidates)}):")
        for index, item in enumerate(candidates):
            print(f"    [{index}] {item['text']}")
        print()

    records = sorted(out_dir.glob(
        f"FAILED_MSG_{SEED_ID}_chain_001*.json")) + sorted(
        out_dir.glob(f"FAILED_MSG_{SEED_ID}_chain_002*.json"))
    already_applied = False
    if not records:
        if not to_write:
            print("already applied: both cache records are present and no "
                  "FAILED_MSG_* records remain.")
            already_applied = True
        else:
            fail(f"no FAILED_MSG_* records found under {out_dir}; "
                 "cannot verify the failure history")
    manifest: list[tuple[Path, Path]] = []
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        is_base = "_rep" not in path.name
        if is_base and record.get("failed_hop") != 1:
            fail(f"{path.name} is a base record at hop "
                 f"{record.get('failed_hop')}, not the original hop-1 "
                 "failure; a later run has already written a new record")
        target = path.with_name(path.name + ".original")
        if target.exists():
            fail(f"archive target already exists: {target.name}")
        manifest.append((path, target))
        print(f"rename  {path.name}  ->  {target.name}  "
              f"(rep {record.get('replicate')}, hop {record.get('failed_hop')}, "
              f"{record.get('error')})")
    print()

    if already_applied:
        print("nothing to write.")
    elif not args.apply:
        print(f"dry run: would append {len(to_write)} cache record(s) and "
              f"rename {len(manifest)} FAILED record(s).")
        print("rerun with --apply to write.")
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as handle:
            for chain, key, raw in to_write:
                handle.write(json.dumps(
                    {"key": key, "text": raw,
                     "model_version": MODEL, "usage": {}},
                    ensure_ascii=False) + "\n")
                print(f"appended chain {chain} cache record")
        for path, target in manifest:
            path.rename(target)
            print(f"renamed {path.name} -> {target.name}")
        print("apply complete.")

    if args.resume_cmd:
        print()
        print("resume with a clean single pass (no --rerun-failed tail):")
        print("  cd scripts/confirmatory")
        print("  sed '/--rerun-failed-pass/d' "
              "serve_generate_llama_musica_job.sh > "
              "/tmp/serve_generate_llama_repair.sh")
        print("  sbatch --account=p201444 --time=08:00:00 "
              "/tmp/serve_generate_llama_repair.sh")
        print("to keep the job script's tail pass instead, submit "
              "serve_generate_llama_musica_job.sh directly.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Audit and repair malformed joint-list responses, then inject them into the cache.

This generalizes the one-off Llama repair scripts to the structural breaks
observed in the Qwen3-32B uniform-list cells:

  key_rename        a misspelled list key, e.g. "parphrases" -> "paraphrases"
  key_quote         a missing quote in the item key, e.g. "text: -> "text":
  missing_delimiter a text value that ends with a curly quote but has no ASCII
                    closing quote before the structural comma or brace
  quote_escape      unescaped ASCII double quotes inside a text value

The repair never changes wording.  It adds missing JSON delimiters, escapes
inner quotes, or renames the list key.  Every candidate repair is parsed with
the frozen ``parse_joint_response`` and accepted only when it yields exactly
``k`` non-empty candidates for the task's list key.

Subcommands (options come after the subcommand):

  audit    read-only diagnosis of the selected failures
  prepare  write repaired response files and a manifest (no cache needed)
  apply    recompute the cache keys, inject the repaired responses, archive the
           FAILED records, and append a ledger entry

The cache and the FAILED records stay on the machine that holds the data.  Use
``prepare`` where the records are and ``apply`` where the response cache lives,
or run both on one machine with ``--logs-root`` and ``--cache-root``.

Targets are one pair per line: ``task condition seed chain``.  With no
``--targets`` file the tool scans for open failures (a FAILED record and no
complete log at any replicate), which requires the complete chain logs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "confirmatory"))

import generate_chains_confirmatory as g  # noqa: E402
import vs_task_prompts  # noqa: E402

SINGLE_STAGE_TASKS = {"paraphrase", "improve", "take_inspiration"}
DEFAULT_HOPS = 200
DEFAULT_K = vs_task_prompts.VS_K


def fail(message: str) -> None:
    print(f"ABORT: {message}", file=sys.stderr)
    sys.exit(1)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Target:
    task: str
    condition: str
    seed: str
    chain: int


@dataclass
class RepairResult:
    raw: str
    repaired: str
    repair_class: str
    changed_lines: int
    candidates: list[dict]
    deviations: list[str]


@dataclass
class Failure:
    target: Target
    record_path: Path
    record: dict

    @property
    def replicate(self) -> int:
        return int(self.record.get("replicate", 0))

    @property
    def hop(self) -> int:
        return int(self.record.get("failed_hop", 0))

    @property
    def stage(self) -> str:
        return str(self.record.get("failed_stage", self.target.task))

    @property
    def model(self) -> str:
        return str(self.record.get("model", ""))

    @property
    def backend(self) -> str:
        return str(self.record.get("backend", "openai_compatible"))

    @property
    def error(self) -> str:
        return str(self.record.get("error", ""))

    @property
    def raw_responses(self) -> list[str]:
        return list(self.record.get("failed_raw_responses") or [])

    @property
    def hop_log(self) -> list[dict]:
        return list(self.record.get("hop_log") or [])


# ---------------------------------------------------------------------------
# Targets and failure records
# ---------------------------------------------------------------------------

def read_targets(path: Path) -> list[Target]:
    targets: list[Target] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            fail(f"{path}:{lineno}: expected 'task condition seed chain', got {line!r}")
        task, condition, seed, chain = parts
        try:
            chain_id = int(chain)
        except ValueError:
            fail(f"{path}:{lineno}: chain is not an integer: {chain!r}")
        targets.append(Target(task, condition, seed, chain_id))
    if not targets:
        fail(f"no targets in {path}")
    return targets


def latest_failure_record(cell_dir: Path, seed: str, chain: int) -> Path | None:
    """The FAILED record at the highest replicate for one pair."""
    records: list[tuple[int, Path]] = []
    pattern = f"FAILED_MSG_{seed}_chain_{chain:03d}*.json"
    for path in sorted(cell_dir.glob(pattern)):
        match = g.STATUS_NAME_RE.match(path.name)
        if match is None or not match["failed"]:
            continue
        records.append((int(match["rep"] or 0), path))
    if not records:
        return None
    return max(records, key=lambda item: item[0])[1]


def load_failure(target: Target, logs_root: Path, model: str) -> Failure | None:
    cell_dir = g.cell_out_dir(logs_root, model, target.task, target.condition)
    if not cell_dir.exists():
        print(f"warning: no cell directory for {target.task}/{target.condition}: {cell_dir}")
        return None
    path = latest_failure_record(cell_dir, target.seed, target.chain)
    if path is None:
        print(f"warning: no FAILED record for {target.seed} chain {target.chain} "
              f"in {target.task}/{target.condition}")
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("model") != model:
        print(f"warning: {path.name}: model {record.get('model')!r} != {model!r}")
    return Failure(target, path, record)


def open_failures(logs_root: Path, model: str, hops: int) -> list[Target]:
    """Every pair with a FAILED record and no complete log at any replicate."""
    found: list[Target] = []
    model_root = logs_root / g.model_dir_name(model) / "confirmatory"
    for task in g.TASK_ORDER:
        for condition in g.CONDITION_ORDER:
            cell_dir = model_root / task / condition
            if not cell_dir.exists():
                continue
            for (seed, chain), status in sorted(g.chain_statuses(cell_dir, hops).items()):
                if status["status"] == "failed":
                    found.append(Target(task, condition, str(seed), int(chain)))
    return found


# ---------------------------------------------------------------------------
# Repair transformations
# ---------------------------------------------------------------------------

def close_missing_delimiter(line: str) -> str:
    """Add the ASCII closing quote a text value is missing.

    Only the observed shape is handled: a ``"text"`` value line whose last
    content character is not an ASCII quote, followed by the structural
    comma, brace, bracket, or whitespace.  The caller validates the result.
    """
    match = re.match(r"^(.*?)(\s*[}\],]*\s*)$", line)
    if match is None:
        return line
    body, suffix = match.group(1), match.group(2)
    body = body.rstrip()
    if not body or body.endswith('"'):
        return line
    return body + '"' + suffix


def escape_inner_quotes(line: str) -> str:
    """Escape ASCII quotes that are content, keeping the JSON delimiters.

    A quote inside a string is treated as a delimiter when the next non-space
    character is one of ``, } ] :``; otherwise it is content and is escaped.
    The result is accepted only if the frozen parser accepts it.
    """
    out: list[str] = []
    index = 0
    in_string = False
    while index < len(line):
        char = line[index]
        if not in_string:
            out.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char == "\\":
            out.append(char)
            if index + 1 < len(line):
                out.append(line[index + 1])
                index += 2
            else:
                index += 1
            continue
        if char == '"':
            following = next((c for c in line[index + 1:] if not c.isspace()), "")
            if following in ",}]:":  # end of the string value
                out.append('"')
                in_string = False
            else:
                out.append('\\"')
            index += 1
            continue
        out.append(char)
        index += 1
    if in_string:
        out.append('"')
    return "".join(out)


def edit_distance(left: str, right: str) -> int:
    """Levenshtein distance, used only to spot a misspelled list key."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, lchar in enumerate(left, 1):
        current = [i]
        for j, rchar in enumerate(right, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (lchar != rchar),
            ))
        previous = current
    return previous[-1]


def nearest_list_key(text: str, expected: str) -> str | None:
    """The unique near-miss key holding a list of text objects, if any."""
    try:
        obj = json.loads(text, strict=False)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or expected in obj:
        return None
    near: list[str] = []
    for key, value in obj.items():
        if not isinstance(value, list):
            continue
        if not all(isinstance(item, dict) and "text" in item for item in value):
            continue
        if edit_distance(str(key), expected) <= 2:
            near.append(str(key))
    return near[0] if len(near) == 1 else None


def _validate(text: str, key: str, k: int,
              require_probabilities: bool) -> tuple[list[dict], list[str]] | None:
    try:
        candidates, deviations = g.parse_joint_response(
            text, key, k, require_probabilities=require_probabilities)
    except Exception:
        return None
    if len(candidates) != k:
        return None
    if any(not candidate.get("text", "").strip() for candidate in candidates):
        return None
    return candidates, deviations


def _line_search(text: str, key: str, k: int,
                 require_probabilities: bool) -> tuple[str, str] | None:
    """Try per-line delimiter and quote repairs; return (text, class)."""
    lines = text.splitlines()
    indexes = [i for i, line in enumerate(lines) if '"text"' in line]
    if not indexes or len(indexes) > 8:
        return None
    options: list[list[tuple[str, str]]] = []
    for i in indexes:
        line = lines[i]
        variants: list[tuple[str, str]] = [(line, "none")]
        if '"probability"' not in line:
            closed = close_missing_delimiter(line)
            if closed != line:
                variants.append((closed, "close"))
        escaped = escape_inner_quotes(line)
        if escaped != line:
            variants.append((escaped, "escape"))
        options.append(variants)
    for combo in itertools.product(*options):
        trial = list(lines)
        for i, (value, _) in zip(indexes, combo):
            trial[i] = value
        candidate = "\n".join(trial)
        if _validate(candidate, key, k, require_probabilities) is None:
            continue
        kinds = {kind for _, kind in combo if kind != "none"}
        if kinds == {"close"}:
            return candidate, "missing_delimiter"
        if kinds == {"escape"}:
            return candidate, "quote_escape"
        return candidate, "mixed"
    return None


def repair_response(raw: str, task: str, stage: str, condition: str,
                    k: int = DEFAULT_K) -> RepairResult | None:
    """Return the first valid structural repair of one raw response."""
    key = vs_task_prompts.VS_TEMPLATES[stage]["key"]
    require_probabilities = condition == "vs_weighted"

    bases: list[tuple[str, str | None]] = [(raw, None)]
    near = nearest_list_key(raw, key)
    if near is not None:
        bases.append((re.sub(rf'"{re.escape(near)}"(\s*:)',
                             rf'"{key}"\1', raw, count=1), "key_rename"))
    if '"text:' in raw:
        bases.append((raw.replace('"text:', '"text":'), "key_quote"))
    if near is not None and '"text:' in raw:
        renamed = re.sub(rf'"{re.escape(near)}"(\s*:)',
                         rf'"{key}"\1', raw, count=1)
        bases.append((renamed.replace('"text:', '"text":'),
                      "key_rename+key_quote"))

    seen: set[str] = set()
    for base, base_class in bases:
        if base in seen:
            continue
        seen.add(base)
        found = _validate(base, key, k, require_probabilities)
        if found is not None:
            changed = sum(1 for a, b in zip(raw.splitlines(), base.splitlines())
                          if a != b)
            return RepairResult(raw, base, base_class or "none", changed, *found)
        line_fix = _line_search(base, key, k, require_probabilities)
        if line_fix is None:
            continue
        repaired, line_class = line_fix
        repair_class = line_class if base_class is None else f"{base_class}+{line_class}"
        found = _validate(repaired, key, k, require_probabilities)
        if found is None:  # defensive; _line_search already validated
            continue
        changed = sum(1 for a, b in zip(raw.splitlines(), repaired.splitlines())
                      if a != b)
        return RepairResult(raw, repaired, repair_class, changed, *found)
    return None


# ---------------------------------------------------------------------------
# Cache key and guards
# ---------------------------------------------------------------------------

def decoding_for(failure: Failure) -> dict:
    for entry in reversed(failure.hop_log):
        temperature = entry.get("temperature")
        top_p = entry.get("top_p")
        if temperature is not None and top_p is not None:
            return {"temperature": float(temperature), "top_p": float(top_p)}
    fail(f"{failure.record_path.name}: no temperature/top_p in the hop log")


def stage_index_for(failure: Failure) -> int:
    if failure.target.task not in SINGLE_STAGE_TASKS:
        fail(f"{failure.target.task}: composite tasks need the intermediate "
             "expand output and are not supported by this tool")
    if failure.stage != failure.target.task:
        fail(f"{failure.record_path.name}: stage {failure.stage!r} does not "
             f"match task {failure.target.task!r}")
    return 0


def input_text(failure: Failure) -> str:
    hop = failure.hop
    entries = failure.hop_log
    if hop <= 1:
        if not entries or entries[0].get("hop") != 0:
            fail(f"{failure.record_path.name}: hop log has no hop 0")
        return entries[0]["text"]
    previous = next((entry for entry in entries if entry.get("hop") == hop - 1),
                    None)
    if previous is None:
        fail(f"{failure.record_path.name}: hop log has no hop {hop - 1}")
    return previous["text"]


def check_previous_hop(failure: Failure, cache: g.CallCache, decoding: dict,
                       tkwargs: dict) -> None:
    """Verify the config by recomputing a key the cache must already hold."""
    if failure.hop <= 1:
        return
    hop = failure.hop
    entries = failure.hop_log
    previous = next((entry for entry in entries if entry.get("hop") == hop - 1),
                    None)
    if previous is None or "random_seed" not in previous:
        fail(f"{failure.record_path.name}: no random_seed at hop {hop - 1}")
    expected_seed = g.make_seed(
        failure.model, failure.target.task, failure.target.condition, 0,
        failure.target.seed, failure.target.chain, hop - 1, failure.replicate)
    if int(previous["random_seed"]) != expected_seed:
        fail(f"{failure.record_path.name}: hop {hop - 1} random_seed "
             f"{previous['random_seed']} != recomputed {expected_seed}; "
             "the model/task/condition/replicate fields differ from the run")
    previous_input = entries[0]["text"] if hop - 1 == 1 else next(
        entry["text"] for entry in entries if entry.get("hop") == hop - 2)
    messages = g.stage_messages(
        failure.target.task, failure.target.condition, failure.stage, 0,
        DEFAULT_K, previous_input)
    key = g.cache_key(failure.backend, failure.model, messages, decoding,
                      int(previous["random_seed"]), template_kwargs=tkwargs)
    if key not in cache.entries:
        fail(f"{failure.record_path.name}: the cache does not hold the hop "
             f"{hop - 1} key {key}; the decoding, model name, prompts, or "
             "thinking kwargs differ from the run")


def check_hop1_config(failure: Failure, cache: g.CallCache, decoding: dict,
                      tkwargs: dict) -> str:
    """Check the config against any complete chain in the same cell."""
    cell_dir = failure.record_path.parent
    for path in sorted(cell_dir.glob("MSG_*_chain_*.json")):
        match = g.STATUS_NAME_RE.match(path.name)
        if match is None or match["failed"]:
            continue
        try:
            log = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if len(log) < 2 or log[0].get("hop") != 0:
            continue
        entry = next((item for item in log if item.get("hop") == 1), None)
        if entry is None or "random_seed" not in entry:
            continue
        messages = g.stage_messages(
            failure.target.task, failure.target.condition, failure.stage, 0,
            DEFAULT_K, log[0]["text"])
        key = g.cache_key(failure.backend, failure.model, messages, decoding,
                          int(entry["random_seed"]), template_kwargs=tkwargs)
        if key in cache.entries:
            return path.name
    fail(f"{failure.record_path.name}: no complete chain in "
         f"{cell_dir} reproduces a cache key; the decoding, model name, "
         "prompts, or thinking kwargs differ from the run")


def cache_record(failure: Failure, repaired: str, decoding: dict,
                 tkwargs: dict) -> tuple[str, int, list[dict], list[str]]:
    key = vs_task_prompts.VS_TEMPLATES[failure.stage]["key"]
    found = _validate(repaired, key, DEFAULT_K,
                      failure.target.condition == "vs_weighted")
    if found is None:
        fail(f"{failure.record_path.name}: repaired response does not validate")
    candidates, deviations = found
    stage_index = stage_index_for(failure)
    text_in = input_text(failure)
    messages = g.stage_messages(
        failure.target.task, failure.target.condition, failure.stage,
        stage_index, DEFAULT_K, text_in)
    random_seed = g.make_seed(
        failure.model, failure.target.task, failure.target.condition,
        stage_index, failure.target.seed, failure.target.chain, failure.hop,
        failure.replicate)
    cache_key = g.cache_key(failure.backend, failure.model, messages, decoding,
                            random_seed, template_kwargs=tkwargs)
    probabilities = None
    if failure.target.condition == "vs_weighted":
        probabilities = g.normalize_probabilities(candidates, deviations)
    selection = g.select_index(
        candidates, failure.target.condition, random.Random(random_seed),
        probabilities, deviations)
    return cache_key, selection, candidates, deviations


# ---------------------------------------------------------------------------
# Audit, prepare, apply
# ---------------------------------------------------------------------------

def describe(failure: Failure, result: RepairResult | None) -> None:
    raws = failure.raw_responses
    print(f"{failure.target.task}/{failure.target.condition} "
          f"{failure.target.seed} chain {failure.target.chain} "
          f"rep {failure.replicate} hop {failure.hop} "
          f"stage {failure.stage}")
    print(f"  record: {failure.record_path.name}")
    print(f"  error: {failure.error}")
    print(f"  attempts: {len(raws)}  distinct: {len(set(raws))}")
    if not raws:
        print("  no raw response (API error); not repairable by this tool")
        return
    if result is None:
        print("  no structural repair found; leave to the rerun")
        return
    texts = [candidate["text"] for candidate in result.candidates]
    print(f"  repair: {result.repair_class}  changed_lines={result.changed_lines}  "
          f"candidates={len(texts)}")
    print(f"  first: {texts[0][:160]!r}")


def _targets(args) -> list[Target]:
    if args.targets:
        return read_targets(args.targets)
    return open_failures(args.logs_root, args.model, args.hops)


def audit(args) -> None:
    targets = _targets(args)
    findings: list[tuple[Failure, RepairResult | None]] = []
    for target in targets:
        failure = load_failure(target, args.logs_root, args.model)
        if failure is None:
            continue
        result = None
        if failure.raw_responses:
            result = repair_response(failure.raw_responses[0],
                                     target.task, failure.stage,
                                     target.condition)
        findings.append((failure, result))
    for failure, result in findings:
        describe(failure, result)
        print()
    repairable = sum(1 for _, result in findings if result is not None)
    print(f"summary: {len(findings)} open failures, {repairable} repairable")


def prepare(args) -> None:
    targets = _targets(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.jsonl"
    entries: list[dict] = []
    for target in targets:
        failure = load_failure(target, args.logs_root, args.model)
        if failure is None:
            continue
        if not failure.raw_responses:
            print(f"skip {target.seed} chain {target.chain}: no raw response")
            continue
        result = repair_response(failure.raw_responses[0], target.task,
                                 failure.stage, target.condition)
        if result is None:
            print(f"skip {target.seed} chain {target.chain}: no structural repair")
            continue
        decoding = decoding_for(failure)
        tkwargs = g.thinking_kwargs(failure.model)
        cache_key, selection, candidates, _ = cache_record(
            failure, result.repaired, decoding, tkwargs)
        name = (f"{target.task}__{target.condition}__{target.seed}"
                f"__chain_{target.chain:03d}__rep{failure.replicate}"
                f"__hop{failure.hop}.json")
        repaired_path = args.out_dir / name
        repaired_path.write_text(result.repaired, encoding="utf-8")
        entry = {
            "model": failure.model,
            "backend": failure.backend,
            "task": target.task,
            "condition": target.condition,
            "seed": target.seed,
            "chain": target.chain,
            "replicate": failure.replicate,
            "hop": failure.hop,
            "stage": failure.stage,
            "record_name": failure.record_path.name,
            "repaired_name": name,
            "repair_class": result.repair_class,
            "changed_lines": result.changed_lines,
            "raw_sha256": sha256(result.raw),
            "repaired_sha256": sha256(result.repaired),
            "candidates": len(result.candidates),
            "cache_key": cache_key,
            "selected_index": selection,
            "selected_text": candidates[selection]["text"],
            "prepared_at": utc_now(),
        }
        entries.append(entry)
        print(f"prepared {name} ({result.repair_class}, "
              f"{result.changed_lines} changed lines)")
    manifest_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries)
        + ("\n" if entries else ""), encoding="utf-8")
    print(f"\nmanifest: {manifest_path} ({len(entries)} entries)")


def _load_manifest(path: Path) -> list[dict]:
    entries: list[dict] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            fail(f"{path}:{lineno}: {exc}")
    if not entries:
        fail(f"no manifest entries in {path}")
    return entries


def apply(args) -> None:
    entries = _load_manifest(args.manifest)
    repairs_dir = args.manifest.parent
    if args.apply:
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
    caches: dict[Path, g.CallCache] = {}
    for entry in entries:
        model = str(entry.get("model", args.model))
        if model != args.model:
            fail(f"manifest model {model!r} != --model {args.model!r}")
        failure = load_failure(
            Target(entry["task"], entry["condition"], entry["seed"],
                   int(entry["chain"])), args.logs_root, model)
        if failure is None:
            continue
        if failure.record_path.name != entry["record_name"]:
            fail(f"{entry['seed']} chain {entry['chain']}: the latest FAILED "
                 f"record is {failure.record_path.name}, not "
                 f"{entry['record_name']}; rerun prepare")
        repaired_path = repairs_dir / entry["repaired_name"]
        repaired = repaired_path.read_text(encoding="utf-8")
        if sha256(repaired) != entry["repaired_sha256"]:
            fail(f"{repaired_path.name}: content differs from the manifest")
        cache_path = g.cache_file(
            args.cache_root, failure.backend, failure.model,
            failure.target.task, failure.target.condition)
        if not cache_path.exists():
            fail(f"cache file does not exist: {cache_path}")
        cache = caches.get(cache_path)
        if cache is None:
            cache = g.CallCache(cache_path)
            caches[cache_path] = cache
        decoding = decoding_for(failure)
        tkwargs = g.thinking_kwargs(failure.model)
        if failure.hop <= 1:
            guard = check_hop1_config(failure, cache, decoding, tkwargs)
        else:
            check_previous_hop(failure, cache, decoding, tkwargs)
            guard = f"hop {failure.hop - 1}"
        key, selection, candidates, _ = cache_record(
            failure, repaired, decoding, tkwargs)
        if key != entry["cache_key"]:
            fail(f"{failure.record_path.name}: recomputed key {key} != "
                 f"manifest key {entry['cache_key']}")
        existing = cache.entries.get(key)
        if existing is not None:
            if existing.get("text") != repaired:
                fail(f"{failure.record_path.name}: cache already holds a "
                     f"different response for key {key}")
            print(f"{failure.target.seed} chain {failure.target.chain}: "
                  f"already injected")
            continue
        selected = candidates[selection]["text"]
        print(f"{failure.target.seed} chain {failure.target.chain} "
              f"rep {failure.replicate} hop {failure.hop}: key {key[:16]}... "
              f"guard {guard} selected {selection}: {selected[:120]!r}")
        if not args.apply:
            continue
        cache.put(key, {"text": repaired, "model_version": failure.model,
                        "usage": {}})
        archive = failure.record_path.with_name(
            failure.record_path.name + ".original")
        if archive.exists():
            fail(f"archive target already exists: {archive.name}")
        failure.record_path.rename(archive)
        record = {
            "time": utc_now(),
            "model": failure.model,
            "task": failure.target.task,
            "condition": failure.target.condition,
            "seed": failure.target.seed,
            "chain": failure.target.chain,
            "replicate": failure.replicate,
            "hop": failure.hop,
            "stage": failure.stage,
            "repair_class": entry["repair_class"],
            "changed_lines": entry["changed_lines"],
            "original_record": failure.record_path.name,
            "archive": archive.name,
            "cache_key": key,
            "guard": guard,
            "selected_index": selection,
            "selected_text": selected,
            "raw_sha256": entry["raw_sha256"],
            "repaired_sha256": entry["repaired_sha256"],
        }
        with args.ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  injected and archived {archive.name}")
    if not args.apply:
        print("\ndry run: nothing written. rerun with --apply.")


def main() -> None:
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--model", default="Qwen3-32B")
    base.add_argument("--logs-root", type=Path, required=True)

    scan = argparse.ArgumentParser(add_help=False, parents=[base])
    scan.add_argument("--targets", type=Path, default=None,
                      help="task condition seed chain, one per line; "
                           "default: scan for open failures")
    scan.add_argument("--hops", type=int, default=DEFAULT_HOPS)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    audit_parser = sub.add_parser("audit", parents=[scan])
    audit_parser.set_defaults(func=audit)

    prepare_parser = sub.add_parser("prepare", parents=[scan])
    prepare_parser.add_argument("--out-dir", type=Path, required=True)
    prepare_parser.set_defaults(func=prepare)

    apply_parser = sub.add_parser("apply", parents=[base])
    apply_parser.add_argument("--manifest", type=Path, required=True)
    apply_parser.add_argument("--cache-root", type=Path, required=True)
    apply_parser.add_argument("--ledger", type=Path, required=True)
    apply_parser.add_argument("--apply", action="store_true")
    apply_parser.set_defaults(func=apply)

    args = parser.parse_args()
    if not args.logs_root.exists():
        fail(f"logs root does not exist: {args.logs_root}")
    args.func(args)


if __name__ == "__main__":
    main()

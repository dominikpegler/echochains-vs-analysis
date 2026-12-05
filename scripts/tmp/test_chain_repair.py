#!/usr/bin/env python
"""Fixture tests for scripts/tmp/chain_repair.py (no API calls, no cache).

Run: python scripts/tmp/test_chain_repair.py

The Qwen-record test runs only when the copied FAILED records are present
(``~/Dropbox/data_export/echochains/...``); it is skipped otherwise.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chain_repair as cr  # noqa: E402

QWEN_LOGS = (Path.home() / "Dropbox" / "data_export" / "echochains" / "data"
             / "confirmatory" / "logs")
QWEN_TARGETS = HERE / "qwen_open_failures.txt"


def _raw(key: str, texts: list[str], compact: bool = True) -> str:
    items = ", ".join('{"text": "%s"}' % text for text in texts)
    return '{"%s": [%s]}' % (key, items)


FIVE = ["one", "two", "three", "four", "five"]


def test_key_rename() -> None:
    raw = _raw("parphrases", FIVE)
    result = cr.repair_response(raw, "paraphrase", "paraphrase", "uniform_list")
    assert result is not None
    assert result.repair_class == "key_rename"
    assert '"paraphrases"' in result.repaired
    assert len(result.candidates) == 5
    assert [c["text"] for c in result.candidates] == FIVE


def test_key_quote() -> None:
    raw = '{"new_texts": [{"text: "one"}, {"text": "two"}, ' \
          '{"text": "three"}, {"text": "four"}, {"text": "five"}]}'
    result = cr.repair_response(raw, "take_inspiration", "take_inspiration",
                                "uniform_list")
    assert result is not None
    assert "key_quote" in result.repair_class
    assert [c["text"] for c in result.candidates] == FIVE


def test_missing_delimiter() -> None:
    raw = ('{\n  "new_texts": [\n'
           '    {"text": "one"},\n'
           '    {"text": "two"},\n'
           '    {"text": "three"},\n'
           '    {"text": "four"},\n'
           '    {"text": "five\u201d}\n'
           '  ]\n}')
    result = cr.repair_response(raw, "take_inspiration", "take_inspiration",
                                "uniform_list")
    assert result is not None
    assert result.repair_class == "missing_delimiter"
    assert result.candidates[-1]["text"] == "five\u201d"
    assert result.changed_lines == 1


def test_quote_escape() -> None:
    texts = [f'He said "hello {i}" to me.' for i in range(5)]
    raw = _raw("new_texts", texts)
    result = cr.repair_response(raw, "take_inspiration", "take_inspiration",
                                "uniform_list")
    assert result is not None
    assert result.repair_class == "quote_escape"
    assert [c["text"] for c in result.candidates] == texts


def test_prose_is_not_repaired() -> None:
    raw = "Here are five paraphrases:\n1. one\n2. two\n"
    assert cr.repair_response(raw, "paraphrase", "paraphrase",
                              "uniform_list") is None


def test_wrong_count_is_rejected() -> None:
    raw = _raw("new_texts", FIVE[:4])
    assert cr.repair_response(raw, "take_inspiration", "take_inspiration",
                              "uniform_list") is None


def test_targets_file() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "targets.txt"
        path.write_text(
            "# comment\nparaphrase uniform_list VS_S_FIC_001 1\n\n"
            "improve uniform_list VS_S_FIC_017 2\n", encoding="utf-8")
        targets = cr.read_targets(path)
        assert [(t.task, t.condition, t.seed, t.chain) for t in targets] == [
            ("paraphrase", "uniform_list", "VS_S_FIC_001", 1),
            ("improve", "uniform_list", "VS_S_FIC_017", 2),
        ]


def test_latest_failure_record_prefers_rep1() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cell = Path(tmp)
        (cell / "FAILED_MSG_VS_S_FIC_001_chain_001.json").write_text("{}")
        (cell / "FAILED_MSG_VS_S_FIC_001_chain_001_rep1.json").write_text("{}")
        chosen = cr.latest_failure_record(cell, "VS_S_FIC_001", 1)
        assert chosen is not None
        assert chosen.name.endswith("_rep1.json")


def test_qwen_records_if_present() -> None:
    """Validate the 19 copied open failures when the local export exists."""
    logs = QWEN_LOGS / "Qwen3-32B"
    if not logs.exists() or not QWEN_TARGETS.exists():
        print("skip Qwen records: local export not present")
        return
    targets = cr.read_targets(QWEN_TARGETS)
    classes: dict[str, int] = {}
    for target in targets:
        failure = cr.load_failure(target, QWEN_LOGS, "Qwen3-32B")
        assert failure is not None, target
        assert failure.raw_responses, target
        result = cr.repair_response(
            failure.raw_responses[0], target.task, failure.stage,
            target.condition)
        assert result is not None, target
        assert len(result.candidates) == 5, target
        assert all(c["text"].strip() for c in result.candidates), target
        classes[result.repair_class] = classes.get(result.repair_class, 0) + 1
    assert sum(classes.values()) == 19, classes
    print(f"Qwen classes: {classes}")


def main() -> None:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()

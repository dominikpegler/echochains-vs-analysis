"""Fixture tests for the opt-in structural repair hook (no API calls).

Run: python scripts/confirmatory/collection/test_structural_repair.py
"""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_chains_confirmatory as g  # noqa: E402
import structural_repair as sr  # noqa: E402

FIVE = ["one", "two", "three", "four", "five"]


def _raw(key: str, texts: list[str]) -> str:
    items = ", ".join('{"text": "%s"}' % text for text in texts)
    return '{"%s": [%s]}' % (key, items)


class OnceBackend:
    name = "openai_compatible"

    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def call(self, model, messages, decoding, random_seed,
             template_kwargs=None):
        self.calls += 1
        return g.CallResult(self.text, "Qwen3-32B",
                            {"prompt_tokens": 1, "completion_tokens": 1})


def test_key_rename() -> None:
    raw = _raw("parphrases", FIVE)
    result = g.repair_and_parse(raw, "paraphrases", 5, False)
    assert result is not None
    candidates, _, repair_class = result
    assert repair_class == "key_rename"
    assert [c["text"] for c in candidates] == FIVE


def test_key_quote() -> None:
    raw = '{"new_texts": [{"text: "one"}, {"text": "two"}, ' \
          '{"text": "three"}, {"text": "four"}, {"text": "five"}]}'
    result = g.repair_and_parse(raw, "new_texts", 5, False)
    assert result is not None
    assert result[2] == "key_quote"


def test_missing_delimiter() -> None:
    raw = ('{\n  "new_texts": [\n'
           '    {"text": "one"},\n'
           '    {"text": "two"},\n'
           '    {"text": "three"},\n'
           '    {"text": "four"},\n'
           '    {"text": "five\u201d}\n'
           '  ]\n}')
    try:
        g.parse_joint_response(raw, "new_texts", 5, False)
        raise AssertionError("frozen parser accepted a missing delimiter")
    except g.ParseError:
        pass
    result = g.repair_and_parse(raw, "new_texts", 5, False)
    assert result is not None
    assert result[2] == "missing_delimiter"
    assert result[0][-1]["text"] == "five\u201d"


def test_quote_escape() -> None:
    texts = [f'He said "hello {i}" to me.' for i in range(5)]
    raw = _raw("new_texts", texts)
    result = g.repair_and_parse(raw, "new_texts", 5, False)
    assert result is not None
    assert result[2] == "quote_escape"
    assert [c["text"] for c in result[0]] == texts


def test_candidate_repairs_are_lazy_and_unique() -> None:
    raw = _raw("parphrases", FIVE)
    candidates = list(sr.candidate_repairs(raw, "paraphrases"))
    assert candidates
    assert candidates[0][0].count('"paraphrases"') == 1
    assert len({text for text, _ in candidates}) == len(candidates)


def test_stage_call_keeps_raw_and_logs_repair() -> None:
    raw = _raw("parphrases", FIVE)
    backend = OnceBackend(raw)
    with tempfile.TemporaryDirectory() as tmp:
        cache = g.CallCache(Path(tmp) / "cache.jsonl")
        cell = g.CellState(max_retries=1, structural_repair=True)
        record = g.run_stage_call(
            backend, cache, cell,
            model="Qwen3-32B", task="paraphrase",
            condition="uniform_list", stage_name="paraphrase",
            stage_index=0, text_in="The seed text.", seed_id="VS_S_X_001",
            chain_id=1, hop_id=1, replicate=1, k=5,
            decoding={"temperature": 0.7, "top_p": 0.8})
        assert len(record["candidates"]) == 5
        assert "repaired_key_rename" in record["deviations"]
        assert record["raw_response"] == raw  # the model's output is preserved
        stored = next(iter(cache.entries.values()))
        assert stored["text"] == raw  # replay applies the same repair
        assert record["selected_index"] == g.select_index(
            record["candidates"], "uniform_list",
            random.Random(record["random_seed"]), None, [])


def test_stage_call_frozen_mode_fails() -> None:
    raw = _raw("parphrases", FIVE)
    backend = OnceBackend(raw)
    with tempfile.TemporaryDirectory() as tmp:
        cache = g.CallCache(Path(tmp) / "cache.jsonl")
        cell = g.CellState(max_retries=1, structural_repair=False)
        try:
            g.run_stage_call(
                backend, cache, cell,
                model="Qwen3-32B", task="paraphrase",
                condition="uniform_list", stage_name="paraphrase",
                stage_index=0, text_in="The seed text.", seed_id="VS_S_X_001",
                chain_id=1, hop_id=1, replicate=1, k=5,
                decoding={"temperature": 0.7, "top_p": 0.8})
        except g.ChainStageFailure:
            return
        raise AssertionError("frozen mode accepted the key typo")


def main() -> None:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()

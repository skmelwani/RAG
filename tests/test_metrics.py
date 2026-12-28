"""Tests for evaluation metrics and the judge's verdict parsing."""

from __future__ import annotations

import json
import math

import pytest

from evaluation.judge import CORRECTNESS_SCORES, FAITHFULNESS_SCORES, Judge, parse_verdict
from evaluation.metrics import first_relevant_rank, gold_pages, mean, mrr, percentile, recall_at_k
from retrieval.vector_store import SearchResult


def r(doc: str, page: int) -> SearchResult:
    return SearchResult(
        chunk_id=f"{doc}-p{page}", text="t", doc_id=doc, title="T", category="c", page=page, score=0.5
    )


# ---------- retrieval metrics ----------


def test_gold_pages_flattens_sources():
    sources = [{"doc_id": "a", "pages": [3, 4]}, {"doc_id": "b", "pages": [9]}]
    assert gold_pages(sources) == {("a", 3), ("a", 4), ("b", 9)}


def test_first_relevant_rank_is_one_based_and_matches_doc_and_page():
    gold = {("a", 4)}
    assert first_relevant_rank([r("a", 3), r("b", 4), r("a", 4)], gold) == 3  # same page, other doc: no hit
    assert first_relevant_rank([r("a", 4)], gold) == 1
    assert first_relevant_rank([r("a", 5)], gold) is None
    assert first_relevant_rank([], gold) is None


def test_recall_at_k():
    ranks = [1, 3, None, 6]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.5
    assert recall_at_k(ranks, 10) == 0.75
    assert math.isnan(recall_at_k([], 5))


def test_mrr():
    assert mrr([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert mrr([None, None]) == 0.0


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 100) == 5


def test_mean_ignores_none():
    assert mean([1.0, None, 0.0]) == 0.5
    assert math.isnan(mean([None]))


# ---------- judge ----------


@pytest.mark.parametrize(
    "raw, label, score",
    [
        ('{"verdict": "supported", "reason": "ok"}', "supported", 1.0),
        ('{"verdict": " Partly ", "reason": "half"}', "partly", 0.5),
        ('{"verdict": "unsupported"}', "unsupported", 0.0),
    ],
)
def test_parse_verdict_valid(raw, label, score):
    v = parse_verdict(raw, FAITHFULNESS_SCORES)
    assert (v.label, v.score) == (label, score)


@pytest.mark.parametrize("raw", ["not json", '{"verdict": "maybe"}', "[1, 2]", "{}"])
def test_parse_verdict_bad_reply_never_raises(raw):
    v = parse_verdict(raw, CORRECTNESS_SCORES)
    assert v.label is None and v.score is None


class RecordingLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[list[dict], bool]] = []

    def chat(self, messages, json_mode=False):
        self.calls.append((messages, json_mode))
        return self.reply


def test_judge_uses_json_mode_and_includes_evidence():
    llm = RecordingLLM(json.dumps({"verdict": "supported", "reason": "fine"}))
    v = Judge(llm).faithfulness("SBOMs list components [1].", [r("a", 1)])
    messages, json_mode = llm.calls[0]
    assert json_mode is True
    assert "SOURCES:" in messages[1]["content"] and "SBOMs list components" in messages[1]["content"]
    assert v.score == 1.0


def test_judge_correctness_includes_reference():
    llm = RecordingLLM(json.dumps({"verdict": "incorrect", "reason": "wrong"}))
    v = Judge(llm).correctness("Q?", "The reference.", "An answer.")
    assert "REFERENCE: The reference." in llm.calls[0][0][1]["content"]
    assert v.score == 0.0


def test_judge_llm_error_becomes_judge_error_not_crash():
    from evaluation.judge import Judge
    from generation.llm import LLMError, LLMUnavailableError

    class Failing:
        def __init__(self, error):
            self.error = error

        def chat(self, messages, json_mode=False):
            raise self.error

    verdict = Judge(Failing(LLMError("token repeat limit reached"))).correctness("q", "ref", "ans")
    assert verdict.label is None and "token repeat limit" in verdict.reason
    import pytest

    with pytest.raises(LLMUnavailableError):
        Judge(Failing(LLMUnavailableError("down"))).correctness("q", "ref", "ans")

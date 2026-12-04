import pandas as pd
import pytest

from mlops_longterm_stock_prediction.rag.evaluate import (
    first_relevant_rank,
    hit_rate_at_k,
    latency_percentiles,
    list_price_usd,
    mrr_at_k,
    parse_judge,
)
from mlops_longterm_stock_prediction.rag.llm import LLMResponse


def hits(spans: list[tuple[str, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": [d for d, _, _ in spans],
            "start_char": [s for _, s, _ in spans],
            "end_char": [e for _, _, e in spans],
            "rank": range(1, len(spans) + 1),
        }
    )


def test_relevant_chunk_overlaps_the_evidence_span():
    ranking = hits([("D", 0, 100), ("D", 400, 600), ("E", 450, 500), ("D", 500, 700)])
    assert first_relevant_rank(ranking, "D", (550, 580)) == 2


def test_touching_span_is_not_an_overlap():
    assert first_relevant_rank(hits([("D", 0, 100)]), "D", (100, 120)) is None


def test_hit_at_rank_two_gives_reciprocal_rank_half():
    assert mrr_at_k([2], 5) == 0.5
    assert hit_rate_at_k([2], 5) == 1.0
    assert hit_rate_at_k([2], 1) == 0.0


def test_no_hit_gives_zero():
    assert mrr_at_k([None], 5) == 0.0
    assert hit_rate_at_k([None], 5) == 0.0


def test_metrics_average_over_questions():
    ranks = [1, 2, None, 4]
    assert hit_rate_at_k(ranks, 3) == 0.5
    assert mrr_at_k(ranks, 10) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_percentiles():
    latencies = [float(x) for x in range(1, 101)]
    result = latency_percentiles(latencies)
    assert result["p50"] == pytest.approx(50.5)
    assert result["p95"] == pytest.approx(95.05)


def test_judge_reply_is_parsed():
    reply = 'Here: {"score": 4, "hallucinated_source": true, "reason": "ok"}'
    assert parse_judge(reply) == (4, True)


@pytest.mark.parametrize("reply", ["no json", '{"score": 9}', '{"score": "x"}'])
def test_bad_judge_reply_gives_no_score(reply):
    assert parse_judge(reply) == (None, False)


def test_list_price_uses_the_price_of_each_model():
    def response(model, tokens_in, tokens_out):
        return LLMResponse("", model, model, tokens_in, tokens_out, 1.0, 1)

    prices = {"a": {"input": 1.0, "output": 2.0}, "b": {"input": 0.5, "output": 0.5}}
    responses = [response("a", 1_000_000, 500_000), response("b", 2_000_000, 0)]
    assert list_price_usd(responses, prices) == pytest.approx(1.0 + 1.0 + 1.0)

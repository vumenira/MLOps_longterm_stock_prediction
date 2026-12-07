import math
from pathlib import Path

import pandas as pd
import pytest

from mlops_longterm_stock_prediction.rag.config import index_sha, load_rag_config
from mlops_longterm_stock_prediction.rag.evaluate import (
    agreement_metrics,
    answer_metrics,
    check_source_index,
    code_checks,
    documents_from_chunks,
    first_relevant_rank,
    hit_rate_at_k,
    judge_fields,
    latency_percentiles,
    list_price_usd,
    mrr_at_k,
    parse_judge,
    rebuild_hits,
    review_ids,
    review_sheet,
    sweep_config,
)
from mlops_longterm_stock_prediction.rag.index import build_chunk_table
from mlops_longterm_stock_prediction.rag.llm import LLMResponse
from mlops_longterm_stock_prediction.rag.qa import format_context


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


FULL = (
    '{"correctness": 4, "completeness": 3, "relevance": 5, '
    '"unsupported_claim": false, "uses_context": true, "reason": "ok"}'
)


def test_full_judge_reply_is_parsed():
    assert parse_judge(FULL) == {
        "correctness": 4,
        "completeness": 3,
        "relevance": 5,
        "unsupported_claim": False,
        "uses_context": True,
        "reason": "ok",
    }


def test_reply_wrapped_in_text_is_parsed():
    assert parse_judge(f"Here is my grade:\n{FULL}\nThanks.")["completeness"] == 3


def test_one_bad_dimension_is_none_and_the_rest_kept():
    reply = FULL.replace('"completeness": 3', '"completeness": 9').replace(
        '"uses_context": true', '"uses_context": "yes"'
    )
    verdict = parse_judge(reply)
    assert verdict["completeness"] is None
    assert verdict["uses_context"] is None
    assert verdict["correctness"] == 4
    assert verdict["unsupported_claim"] is False


def test_baseline_null_flags_are_not_applicable():
    reply = FULL.replace("false", "null").replace("true", "null")
    verdict = parse_judge(reply)
    assert verdict["unsupported_claim"] is None
    assert verdict["uses_context"] is None


@pytest.mark.parametrize(
    "reply", ["no json", '{"correctness": true}', '{"correctness": 2.5}', "[1]"]
)
def test_bad_reply_gives_no_scores(reply):
    verdict = parse_judge(reply)
    assert verdict["correctness"] is None
    assert verdict["completeness"] is None


def row(**values):
    base = {
        "refusal": False,
        "cited": ["D-001"],
        "cited_unknown": [],
        "retrieval_hit": True,
        "citation_hit": True,
        "shared_run_words": 0,
        "correctness": 5,
        "completeness": 5,
        "relevance": 5,
        "unsupported_claim": False,
        "uses_context": True,
    }
    return base | values


THREE = [
    row(shared_run_words=14),
    row(
        retrieval_hit=False,
        citation_hit=False,
        cited=["D-001", "X-009"],
        cited_unknown=["X-009"],
        correctness=2,
        completeness=2,
        relevance=4,
        unsupported_claim=True,
        uses_context=False,
    ),
    row(
        refusal=True,
        cited=[],
        citation_hit=False,
        correctness=1,
        completeness=1,
        relevance=5,
        uses_context=False,
    ),
]


def test_run_metrics_on_a_hit_a_miss_and_a_refusal():
    m = answer_metrics(THREE)
    assert m["citation_valid_rate"] == 0.5
    assert m["cites_any_rate"] == 1.0
    assert m["citation_hit_rate"] == 1.0
    assert m["refusal_rate"] == pytest.approx(1 / 3)
    assert m["refusal_rate_on_hit"] == 0.5
    assert m["refusal_rate_on_miss"] == 0.0
    assert m["hallucination_rate"] == pytest.approx(1 / 3)
    assert m["hallucination_rate_on_hit"] == 0.0
    assert m["hallucination_rate_on_miss"] == 1.0
    assert m["uses_context_rate"] == 0.5
    assert m["shared_run_mean"] == 7.0
    assert m["verbatim_rate"] == 0.5
    assert m["judge.correctness_mean"] == pytest.approx(8 / 3)
    assert m["judge.completeness_mean"] == pytest.approx(8 / 3)
    assert m["judge.relevance_mean"] == pytest.approx(14 / 3)
    assert m["answer_score"] == pytest.approx((8 / 3 - 1) / 4)
    assert m["judge_unparsed"] == 0
    assert "hallucinated_source_rate" not in m


def test_baseline_groups_without_retrieval_are_nan():
    rows = [
        row(
            retrieval_hit=None,
            citation_hit=None,
            cited=[],
            unsupported_claim=None,
            uses_context=None,
        )
    ]
    m = answer_metrics(rows)
    for name in (
        "refusal_rate_on_hit",
        "refusal_rate_on_miss",
        "hallucination_rate",
        "citation_hit_rate",
        "uses_context_rate",
    ):
        assert math.isnan(m[name]), name


def test_code_checks_find_a_citation_hit():
    hits = pd.DataFrame(
        {
            "chunk_id": ["KO-2025-1A-001", "KO-2025-1A-002"],
            "doc_id": ["D", "D"],
            "start_char": [0, 400],
            "end_char": [500, 900],
            "rank": [1, 2],
        }
    )
    record = {"doc_id": "D", "evidence": "costs rose"}
    cites_other = code_checks(
        record,
        "Costs rose. Sources: [KO-2025-1A-001]",
        ["KO-2025-1A-001", "KO-2025-1A-002"],
        hits,
        (600, 650),
    )
    assert cites_other["citation_hit"] is False
    hit = code_checks(
        record,
        "x Sources: [KO-2025-1A-002]",
        ["KO-2025-1A-001", "KO-2025-1A-002"],
        hits,
        (600, 650),
    )
    assert hit["retrieval_hit"] is True
    assert hit["citation_hit"] is True
    assert cites_other["shared_run_words"] == 2
    baseline = code_checks(record, "Costs rose.", [], None, (600, 650))
    assert baseline["retrieval_hit"] is None
    assert baseline["citation_hit"] is None


def test_list_price_uses_the_price_of_each_model():
    def response(model, tokens_in, tokens_out):
        return LLMResponse("", model, model, tokens_in, tokens_out, 1.0, 1)

    prices = {"a": {"input": 1.0, "output": 2.0}, "b": {"input": 0.5, "output": 0.5}}
    responses = [response("a", 1_000_000, 500_000), response("b", 2_000_000, 0)]
    assert list_price_usd(responses, prices) == pytest.approx(1.0 + 1.0 + 1.0)


CONFIG = load_rag_config()
SNAPSHOT = pd.DataFrame(
    {
        "chunk_id": ["KO-2025-1A-000", "KO-2025-1A-001", "KO-2025-1A-002"],
        "doc_id": ["KO-2025-1A"] * 3,
        "start_char": [0, 10, 20],
        "end_char": [15, 25, 30],
        "text": ["first chunk", "second chunk", "third chunk"],
        "embedding": [[1.0], [0.0], [0.5]],
    }
)


def test_mismatched_index_sha_stops_with_both_hashes():
    with pytest.raises(ValueError) as error:
        check_source_index({"index_sha": "aaaaaaaaaaaa"}, CONFIG)
    assert "aaaaaaaaaaaa" in str(error.value)
    assert index_sha(CONFIG) in str(error.value)
    check_source_index({"index_sha": index_sha(CONFIG)}, CONFIG)


def test_rebuilt_context_equals_format_context_in_the_same_order():
    ids = ["KO-2025-1A-002", "KO-2025-1A-000"]
    hits = rebuild_hits(SNAPSHOT, ids)
    expected = SNAPSHOT.set_index("chunk_id").loc[ids].reset_index()
    assert format_context(hits) == format_context(expected)
    assert list(hits["rank"]) == [1, 2]
    assert rebuild_hits(SNAPSHOT, []) is None
    with pytest.raises(ValueError, match="KO-2025-1A-099"):
        rebuild_hits(SNAPSHOT, ["KO-2025-1A-099"])


def test_review_sheet_lists_the_answers_without_judge_values():
    records = {
        "KO-1": {"question": "Q?", "reference_answer": "Ref."},
        "MSFT-3": {"question": "Q2?", "reference_answer": "Ref2."},
    }
    rows = [
        {
            "id": "KO-1",
            "answer": "A [KO-2025-1A-000]",
            "chunk_ids": ["KO-2025-1A-000"],
            "correctness": 5,
            "judge_reason": "SECRET",
        },
        {"id": "MSFT-3", "answer": "B", "chunk_ids": [], "correctness": 1},
    ]
    sheet = review_sheet(rows, records, SNAPSHOT)
    assert sheet.count("\n## ") == 2
    assert "first chunk" in sheet
    assert "SECRET" not in sheet
    assert "correctness: " not in sheet


def test_review_ids_are_the_lab3_hand_check_plus_msft3():
    ids = review_ids(Path(__file__).parents[1] / "eval" / "hand_scores.jsonl")
    assert len(ids) == 13
    assert ids[-1] == "MSFT-3"


JUDGED = pd.DataFrame(
    {
        "id": ["A", "B", "C"],
        "judge_score": [5, 2, None],
        "correctness": [5, 2, 4],
        "completeness": [4, 3, 1],
        "relevance": [5, 5, 5],
        "unsupported_claim": [False, True, False],
        "uses_context": [True, True, False],
    }
)


def test_old_format_agreement_keeps_its_metrics():
    hand = [{"id": "A", "score": 5}, {"id": "B", "score": 4}, {"id": "C", "score": 3}]
    assert agreement_metrics(hand, JUDGED) == {
        "judge_agreement_n": 2,
        "judge_agreement_exact": 0.5,
        "judge_agreement_within_1": 0.5,
    }


def test_new_format_agreement_per_dimension():
    hand = [
        {
            "id": "A",
            "correctness": 5,
            "completeness": 5,
            "relevance": 5,
            "unsupported_claim": False,
            "uses_context": True,
        },
        {
            "id": "B",
            "correctness": 1,
            "completeness": 3,
            "relevance": 5,
            "unsupported_claim": False,
            "uses_context": True,
        },
    ]
    m = agreement_metrics(hand, JUDGED)
    assert m["judge_agreement_n"] == 2
    assert m["judge_agreement.correctness_exact"] == 0.5
    assert m["judge_agreement.correctness_within_1"] == 1.0
    assert m["judge_agreement.completeness_exact"] == 0.5
    assert m["judge_agreement.completeness_within_1"] == 1.0
    assert m["judge_agreement.relevance_exact"] == 1.0
    assert m["judge_agreement.unsupported_claim_match"] == 0.5
    assert m["judge_agreement.uses_context_match"] == 1.0
    assert m["judge_agreement.uses_context_n"] == 2


FIXTURE = Path(__file__).parent / "fixtures" / "aapl_10k_2026.txt"


def test_chunk_sizes_give_distinct_index_sha():
    shas = {index_sha(sweep_config(CONFIG, size)) for size in (200, 300, 500)}
    assert len(shas) == 3
    assert index_sha(sweep_config(CONFIG, CONFIG["index"]["chunk_words"])) == index_sha(
        CONFIG
    )
    assert CONFIG["index"]["chunk_words"] == 300


def test_rechunking_the_rebuilt_document_reproduces_the_offsets():
    document = {
        "doc_id": "AAPL-2026-1A",
        "ticker": "AAPL",
        "section": "1A",
        "accession": "0000320193-26-000001",
        "fiscal_year": "2026",
        "filing_date": "2026-10-30",
        "text": FIXTURE.read_text()[:30_000],
    }
    built = build_chunk_table([document], CONFIG)
    (rebuilt,) = documents_from_chunks(built)
    again = build_chunk_table([rebuilt], CONFIG)
    columns = ["chunk_id", "start_char", "end_char", "text"]
    pd.testing.assert_frame_equal(built[columns], again[columns])
    assert rebuilt["ticker"] == "AAPL"


def test_flags_are_not_applicable_without_excerpts_whatever_the_judge_says():
    parsed = parse_judge(FULL)
    assert judge_fields(parsed, has_excerpts=True) == parsed | {
        "judge_refusal_override": False
    }
    baseline = judge_fields(parsed, has_excerpts=False)
    assert baseline["unsupported_claim"] is None
    assert baseline["uses_context"] is None
    assert baseline["correctness"] == 4


def test_refusal_scores_correctness_one_when_the_reference_has_an_answer():
    lenient = parse_judge(FULL.replace('"correctness": 4', '"correctness": 5'))
    fixed = judge_fields(lenient, True, refusal=True, reference="It rose 68%.")
    assert fixed["correctness"] == 1
    assert fixed["completeness"] == 1
    assert fixed["judge_refusal_override"] is True
    kept = judge_fields(lenient, True, refusal=False, reference="It rose 68%.")
    assert kept["correctness"] == 5
    assert kept["judge_refusal_override"] is False
    assert (
        answer_metrics([row(judge_refusal_override=True)])["judge_refusal_overrides"]
        == 1
    )

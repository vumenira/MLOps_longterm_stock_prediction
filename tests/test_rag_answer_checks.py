from mlops_longterm_stock_prediction.rag.answer_checks import (
    check_answer,
    cited_ids,
    is_refusal,
    longest_shared_run,
)
from mlops_longterm_stock_prediction.rag.prompts import REFUSAL, prompt_path

ANSWER = (
    "Margins rose on product mix [AAPL-2026-7-005].\n"
    "Sources: [AAPL-2026-7-005] [AAPL-2026-7-006]"
)


def test_ids_are_found_inline_and_in_the_sources_line():
    assert cited_ids(ANSWER) == ["AAPL-2026-7-005", "AAPL-2026-7-006"]


def test_cited_id_that_was_not_given_is_unknown():
    result = check_answer(ANSWER, ["AAPL-2026-7-005", "AAPL-2026-7-009"])
    assert result == {
        "cited": ["AAPL-2026-7-005", "AAPL-2026-7-006"],
        "cited_unknown": ["AAPL-2026-7-006"],
        "refusal": False,
    }


def test_exact_refusal_with_whitespace_is_a_refusal():
    assert is_refusal(f"  {REFUSAL}\n")
    assert check_answer(REFUSAL, ["X-2026-1A-001"]) == {
        "cited": [],
        "cited_unknown": [],
        "refusal": True,
    }


def test_longer_reply_containing_the_refusal_is_not_a_refusal():
    assert not is_refusal(f"{REFUSAL} But revenue grew 5%.")


def test_twelve_shared_words():
    evidence = (
        "Net sales increased during 2026 compared to 2025 primarily due to "
        "higher iPhone demand in Greater China."
    )
    answer = (
        "In short, revenue increased during 2026 compared to 2025 primarily due "
        "to higher iPhone demand, the filing says."
    )
    assert longest_shared_run(answer, evidence) == 12


def test_no_shared_words():
    assert longest_shared_run("alpha beta", "gamma delta") == 0
    assert longest_shared_run("", "gamma") == 0


def test_answer_prompt_states_the_refusal_sentence():
    assert REFUSAL in prompt_path("answer_rag").read_text()

import pytest

from mlops_longterm_stock_prediction.rag.prompts import (
    PROMPTS,
    file_sha,
    prompt_path,
    prompt_sha,
    render,
)


@pytest.mark.parametrize("name", PROMPTS)
def test_every_prompt_is_a_packaged_file(name):
    assert prompt_path(name).is_file()
    assert len(prompt_sha(name)) == 64


def test_one_byte_edit_changes_the_hash(tmp_path):
    path = tmp_path / "prompt.md"
    original = prompt_path("answer_rag").read_bytes()
    path.write_bytes(original)
    before = file_sha(path)
    path.write_bytes(original + b" ")
    assert file_sha(path) != before
    assert before == prompt_sha("answer_rag")


def test_render_fills_placeholders():
    text = render("answer_rag", ticker="KO", context="[KO-1] text", question="What?")
    assert "$" not in text
    assert "[KO-1] text" in text


def test_render_fails_on_a_missing_value():
    with pytest.raises(KeyError):
        render("answer_rag", ticker="KO", question="What?")

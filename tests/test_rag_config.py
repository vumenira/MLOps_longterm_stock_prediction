import copy

from mlops_longterm_stock_prediction.rag.config import (
    config_sha,
    index_sha,
    load_rag_config,
)


def test_packaged_config_has_three_sections():
    assert set(load_rag_config()) == {"index", "retrieval", "llm"}


def test_top_k_does_not_change_index_sha():
    config = load_rag_config()
    changed = copy.deepcopy(config)
    changed["retrieval"]["top_k"] += 1
    assert index_sha(changed) == index_sha(config)
    assert config_sha(changed) != config_sha(config)


def test_llm_settings_do_not_change_index_sha():
    config = load_rag_config()
    changed = copy.deepcopy(config)
    changed["llm"]["answer_model"] = "another-model"
    assert index_sha(changed) == index_sha(config)


def test_chunk_size_changes_index_sha():
    config = load_rag_config()
    changed = copy.deepcopy(config)
    changed["index"]["chunk_words"] += 1
    assert index_sha(changed) != index_sha(config)

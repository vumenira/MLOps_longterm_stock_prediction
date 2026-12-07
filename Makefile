.PHONY: setup lint format-check test deploy ingest train promote reproduce index explain ask eval questions

setup:
	uv sync

lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

test:
	uv run pytest

deploy:
	databricks bundle deploy

ingest:
	databricks bundle run ingest --params batch_start=$(BATCH_START),batch_end=$(BATCH_END)

train:
	databricks bundle run train $(if $(KINDS),--params '"kinds=$(KINDS)"')

promote:
	uv run python scripts/model_info.py promote $(VERSION) --reason "$(REASON)"

reproduce:
	scripts/reproduce.sh $(VERSION)

index:
	databricks bundle run build_index

ask:
	HF_HUB_DISABLE_XET=1 uv run --group rag python -m mlops_longterm_stock_prediction.rag.qa --ticker $(TICKER) --question "$(QUESTION)"

explain:
	HF_HUB_DISABLE_XET=1 uv run --group rag python -m mlops_longterm_stock_prediction.rag.explain --ticker $(TICKER)

questions:
	uv run python -m mlops_longterm_stock_prediction.rag.questions

eval:
	HF_HUB_DISABLE_XET=1 uv run --group rag python -m mlops_longterm_stock_prediction.rag.evaluate $(MODE) $(if $(K),--k $(K)) $(if $(RUN_ID),--run-id $(RUN_ID)) $(if $(HAND_SCORES),--hand-scores $(HAND_SCORES)) $(if $(CHUNK_WORDS),--chunk-words $(CHUNK_WORDS))

.PHONY: setup lint format-check test deploy ingest train promote reproduce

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

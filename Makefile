.PHONY: setup lint format-check test deploy ingest train promote reproduce index explain ask eval questions images up smoke bench down export-monitoring calibrate replay monitor export-features agent agent-trace agent-demo agent-eval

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

export-monitoring:
	uv run python -m scripts.export_monitoring

export-features:
	uv run python -m scripts.export_features

AGENT := uv run python -m mlops_longterm_stock_prediction.agent

agent:
	@$(AGENT) run $(if $(Q),--question "$(Q)") $(foreach f,$(FAULT),--fault $(f)) $(if $(TEMP),--temp $(TEMP))

agent-trace:
	@$(AGENT) trace $(RUN)

agent-demo:
	@$(AGENT) demo $(if $(TEMP),--temp $(TEMP))

agent-eval:
	@MLFLOW_DISABLE_AGENT_HINT=1 uv run python -m mlops_longterm_stock_prediction.agent.evaluate --temp $(or $(TEMP),0) $(if $(ONLY),--only $(ONLY))

calibrate:
	uv run --group monitoring python -m scripts.calibrate_threshold

replay:
	uv run python -m scripts.replay --batch $(BATCH) $(if $(ROWS),--rows $(ROWS))

TAG := $(shell git rev-parse --short=12 HEAD)

images:
	@test -z "$$(git status --porcelain --untracked-files=no)" || { \
		echo "refusing to build: uncommitted changes, the image tag would not match its code"; \
		git status --short --untracked-files=no; exit 1; }
	minikube image build -t ml-service:$(TAG) -f deploy/ml.Dockerfile --build-opt=build-arg=GIT_COMMIT=$(TAG) .
	minikube image build -t llm-service:$(TAG) -f deploy/llm.Dockerfile --build-opt=build-arg=GIT_COMMIT=$(TAG) .
	minikube image build -t drift-monitor:$(TAG) -f deploy/monitor.Dockerfile --build-opt=build-arg=GIT_COMMIT=$(TAG) .

up:
	scripts/cluster.sh up

smoke:
	scripts/cluster.sh smoke

bench:
	scripts/cluster.sh bench

monitor:
	scripts/cluster.sh monitor

down:
	scripts/cluster.sh down

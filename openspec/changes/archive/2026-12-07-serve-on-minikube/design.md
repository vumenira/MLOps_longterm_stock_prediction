# Design

## Context

- **The model to serve.** The model is registered in Unity Catalog as `stocks.dev_bhnyshchenko_gold.excess_return_quantiles`.
  - `champion` = v9, the momentum baseline, which uses only `ret_12m`;
  - v10 is LightGBM on the same target and data (`gold.features@v10`), all 13 features.

  Both are pyfunc models (`model/pyfunc.py` `QuantileForecaster`) logged with `code_paths` (the package) and pip requirements without PyTorch. Their input is `FEATURES` (12 numeric + `sector`), and the output is the columns `q0.1 … q0.9`.
- **The Q&A to serve.** `rag/qa.py` (`Retriever`, `answer_from_hits`) and `rag/index.py` (`download_snapshot`, `check_index_sha`) already form the query path. `rag/llm.py` `make_client` takes the host and token from `databricks.sdk.WorkspaceClient`, which also reads `DATABRICKS_HOST` and `DATABRICKS_TOKEN` from the environment, so no code change is needed for credentials in a pod.
- **Exporting from Databricks without a job.** `scripts/export_forecasts.py` already uses the statement execution API on the workspace's SQL warehouse to read features.
- **The laptop.** Apple Silicon (`arm64`), 16 GB. Minikube is not installed, and Docker Desktop is not running (checked 2026-12-07). The MLflow client in `uv.lock` is 3.18.0.
- **Platform decision** (design.md 6.1, 2026-11-16): Databricks for the whole system, with Minikube as a secondary copy. This change revises it for serving only (Decision 1).

## Goals / Non-Goals

**Goals:**
- Every Lab 4 serving requirement, with the proofs it names: a readiness failure with no model, promotion without a rebuild, one command from a clean clone.
- About 0 DBU at rest. Databricks is touched only to mirror a model version, to download the index snapshot, and for `/ask` calls.
- A layout that adds one top-level folder at most.

**Non-Goals:**
- No monitoring stack, request log or drift job; that is the change `monitor-drift`. This change only exposes `/metrics`.
- No feature lookup in the service: the request carries the features.
- No GPU, no LLM in the cluster, no Helm.
- No Databricks Model Serving endpoint.
- No ingress or TLS: the services are reached by `kubectl port-forward`.

## Decisions

**1. Minikube is the online serving path; no Databricks Model Serving endpoint.**
- Lab 4 grades the services on Minikube.
- An endpoint, even with scale-to-zero, counts against the daily quota that ingestion, training and the LLM calls already share.
- design.md 6.1, 6.2 and 7.4 are revised, and the endpoint goes to 7.1 as a rejected alternative.
- Batch scoring into `gold.predictions` stays a planned Databricks job, outside this change.

**2. Layout: Python under `src/`, everything else under one new `deploy/`.**

```
src/mlops_longterm_stock_prediction/serving/
    common.py         health state, Prometheus middleware, commit/version info
    ml_app.py         FastAPI: /predict
    llm_app.py        FastAPI: /ask
    registry_sync.py  UC -> in-cluster registry mirror (init container)
deploy/
    ml.Dockerfile, llm.Dockerfile, mlflow.Dockerfile (only if the patch is needed)
    k8s/              kustomization.yaml, namespace, mlflow, ml-service, llm-service
```

`make up` lives in the `Makefile`, with a helper shell script in `scripts/`. Alternative: a separate repository for deployment. Rejected, because the image tag must equal the commit of the code it contains, which is simplest in one repository.

**3. The tracking server in the cluster.**
- Image `ghcr.io/mlflow/mlflow:v3.18.0`, the same version as the client in `uv.lock`, to avoid client-server mismatches. The course pins 3.16.1; the difference is recorded.
- `mlflow server --workers 1 --backend-store-uri sqlite:////mlflow/mlflow.db --serve-artifacts --artifacts-destination /mlflow/artifacts --allowed-hosts '*' --host 0.0.0.0`.
- A PersistentVolumeClaim of 1 Gi (Minikube's default storage class); memory limit 768 Mi (512 Mi planned; see Decision 10).
- If the pod exits with code 132, `deploy/mlflow.Dockerfile` adds `cryptography==46.0.5`, built with `minikube image build`.
- Revised during apply (2026-12-07): no exit 132 on arm64, so no patch image. With a memory limit, the server's job runner (about ten consumer processes of 120 MB) was OOM-killed even at 1.5 Gi; the Deployment sets `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`.
- Alternative: PostgreSQL + MinIO as in the course stack. Rejected, because two more pods in 4 GB add nothing to what Lab 4 grades.

**4. Registry mirror as an init container of the ML Deployment.**

`registry_sync` runs in the ML image with `MLFLOW_TRACKING_URI=http://mlflow:5000` and the Databricks Secret:
1. It reads the Unity Catalog version that carries `SERVING_ALIAS` (default `champion`).
2. If a version in the cluster registry `excess_return_quantiles` has the tag `uc_version=<n>`, it only sets the alias and exits.
3. Otherwise:
   - it downloads `models:/<uc name>/<n>` with `mlflow.artifacts.download_artifacts` (registry API and cloud storage, no compute);
   - it starts a run in the cluster experiment `serving_mirror`, logs the model directory as the artifact `model`, and registers `runs:/<run>/model`;
   - it copies the tags `git_commit`, `data_version`, `benchmark`, `model_kind` and `feature_version`, adds `uc_name` and `uc_version`, and sets the alias.
4. If the alias does not exist in Unity Catalog, it logs a warning and exits 0. The service then finds no model and stays not ready, which is the readiness demo. Network and authentication errors exit non-zero, so the pod shows `Init:Error`.

Promotion is `make promote VERSION=10 REASON=...` (Unity Catalog), then `kubectl rollout restart deployment/ml-service`. The old pod keeps serving until the new one is ready.

Alternatives:
- A separate `make sync-model` Job: one more manual step per promotion.
- Promoting only in the cluster registry: two places to move an alias, and the history of reasons (`champion_reason` tags) would split.

**5. Request contract: the request carries the features.**

```
POST /predict
{"rows": [{"ticker": "JNJ", "as_of": "2026-04-17", "features": {"ret_1m": ..., "sector": "Health Care"}}]}
200 {"model": {"name": ..., "alias": "champion", "version": "1", "uc_version": "9", "git_commit": ...},
     "predictions": [{"ticker": "JNJ", "as_of": "2026-04-17", "q0.1": ..., "q0.9": ...}]}
```

- The schema of `features` is built from `FEATURES`. A missing feature gives 422.
- Values may be `null` where the training data allowed it: the baseline handles a missing `ret_12m` with its unconditional quantiles, and LightGBM handles missing values natively.
- This closes the "Assumption (decided in Lab 4)" of design.md 6.1: the analyst's client or the replay script sends rows from `gold.features`.
- Rejected:
  - the service queries Databricks for the latest features: a SQL warehouse per request, which is quota and latency;
  - a daily snapshot inside the pod: it adds a refresh job, and Lab 4 sends held-out rows anyway.

**6. Readiness from a background loader.**

Each app starts uvicorn at once:
- `/health/live` returns 200 while the process runs;
- a background thread loads the model, or the index and embedder, with a retry every 15 s;
- `/health/ready` returns 503 with the reason until the load and a self-test pass. The self-test is a prediction on the model's input example, or an embedding of a fixed query.

Probes:
- readiness: `/health/ready`, period 5 s, failure threshold 2;
- liveness: `/health/live`, period 10 s, failure threshold 3, initial delay 10 s.

Liveness does not depend on the model, so a missing model never makes Kubernetes restart the pod in a loop; the pod just gets no traffic. The ready body reports:
- for both services: the commit, the config hash and the model or index version;
- for the LLM service also: `config_sha`, `index_sha` and the prompt hashes.

**7. Images built inside Minikube, tag = commit.**

`make images`:
1. Refuse a dirty tree (`git status --porcelain --untracked-files=no`).
2. Set `TAG=$(git rev-parse --short=12 HEAD)`.
3. Run `minikube image build -t ml-service:$TAG -f deploy/ml.Dockerfile .` and the same for `llm-service`.

There is no external registry: Minikube's own image store is the "container registry" of Appendix 3 (the course lists it), with `imagePullPolicy: IfNotPresent`. The commit is passed as the build argument and environment variable `GIT_COMMIT`, and as the label `org.opencontainers.image.revision`. The manifests get the tag through `kubectl kustomize deploy/k8s | sed` in the Makefile (no `kustomize` binary needed).

The images:
- **ML:** `python:3.12-slim`, plus `libgomp1` for LightGBM, `uv sync --frozen --no-dev` (no PyTorch, no `rag` group). Expected under 700 MB.
- **LLM:**
  - the same base, plus the CPU-only PyTorch wheel for `linux/aarch64` installed first from `download.pytorch.org/whl/cpu` (as `torch_arm` in `databricks.yml`), then the `rag` group without reinstalling torch;
  - MiniLM is downloaded at build time into the image's Hugging Face cache, so the pod needs no Hugging Face access. It is a fixed model named in `rag.yml`, not a registered model; the registry rule applies to the forecast model.
  - Expected about 1.5 GB.

**8. Configuration and secrets.**
- **ConfigMap `serving-config`:** `SERVING_ALIAS`, `MODEL_NAME` and `MLFLOW_TRACKING_URI`.
- **ConfigMap `rag-config`:** created from `src/mlops_longterm_stock_prediction/configs/rag.yml` with `kubectl create configmap --from-file … --dry-run=client -o yaml | kubectl apply -f -`. It is mounted at `/config/rag.yml`, and `RAG_CONFIG` points there; `load_rag_config(path)` already accepts a path. The file is the same one the evaluation reads, so `/health/ready` reports the same `config_sha`. Prompts stay in the image: they are code, hashed per commit.
- **Secret `databricks`:** `DATABRICKS_HOST` and `DATABRICKS_TOKEN`.
  - `make up` creates it from the environment, or from a git-ignored `.env`.
  - If no token is given, it creates a personal access token with a 30-day lifetime via `databricks tokens create`.
  - CLI OAuth tokens expire after an hour, so they cannot be used in a pod.
  - Whether Free Edition allows personal access tokens is checked in the spike (task 1.2).

**9. LLM service start-up.** The index snapshot is downloaded at start-up with `download_snapshot` into an `emptyDir`, through the Files API with no compute, then `check_index_sha` runs. `/ask` = `Retriever.retrieve` + `answer_from_hits` + the citation checks from `improve-llm-evaluation`. The `rag.yml` `llm.base_url: null` resolves to the workspace from `DATABRICKS_HOST`.

**10. Resources** (requests / limits):

| Component | Requests | Limits |
| --- | --- | --- |
| MLflow | 384 Mi | 768 Mi (revised during apply: measured 495 Mi at start) |
| ML service | 256 Mi | 512 Mi |
| LLM service | 768 Mi | 1.2 Gi |

Together with the Kubernetes system pods (about 600 Mi), this leaves about 1.2 Gi of the 4 GB for the monitoring stack of `monitor-drift`.

**11. `make up` and its timing.** It runs, in order, each step failing fast:
1. `minikube start --memory 4096 --cpus 2 --kubernetes-version v1.30.0` if not running;
2. `make images`;
3. the namespace `stocks`, the Secret and the ConfigMaps;
4. `kubectl apply` of the manifests;
5. `kubectl rollout status` for `mlflow`, `ml-service` and `llm-service`;
6. `make smoke`: port-forward, one `/predict` on a stored example row and one `/ask`;
7. print the elapsed time.

`make down` deletes the namespace; `minikube delete` is left to the user. The README states the measured time, and which steps can be cached: image layers, and `minikube start` when the cluster already exists.

**12. Benchmarks for 6.3 and 7.3.** `scripts/bench_serving.py` sends 300 `/predict` requests and 20 `/ask` requests through the port-forward and reports p50 and p95. `kubectl top pods` (the metrics-server addon, enabled only for the measurement) reports memory. These numbers replace the 6.3 budget assumptions for the online path.

## Risks / Trade-offs

- **[Free Edition refuses personal access tokens, or their lifetime is short]** → Spike first (task 1.2). Fallback: OAuth machine-to-machine credentials for a service principal, if Free Edition allows one. Otherwise `make up` refreshes the Secret from the CLI profile before each run, and the README says so.
- **[The LLM image cannot install CPU torch from the lockfile on arm64]** → Install the CPU wheel explicitly, then the group with `--no-install-package torch`, and verify by `python -c "import torch; print(torch.__version__)"` in the image.
- **[An MLflow 3.18 server on arm64 crashes (exit 132)]** → The one-line patch image (Decision 3).
- **[Memory pressure in 4 GB once monitoring is added]** → The limits in Decision 10. `kubectl top` is measured in 7.3, and the LLM service is the first to scale to 0 replicas if needed (documented in 6.7).
- **[Two registries drift apart]** → Unity Catalog is the only place an alias is moved by hand. The mirror is overwritten from it on every restart and records `uc_version`, and `/predict` reports both versions.
- **[A reviewer without our workspace]** → The same prerequisite as Labs 2–3: their own Free Edition workspace with `make deploy ingest train promote` done, written in the README prerequisites.

## Migration Plan

- Nothing in Databricks changes. `make up` and `make down` are additive.
- Rollback of a promotion: `make promote VERSION=9 REASON=...` and a restart.

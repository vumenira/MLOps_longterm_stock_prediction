# Proposal

## Why

Lab 4 asks for the Lab 2 model and the Lab 3 LLM component as two containers with a health contract, deployed to Minikube next to a tracking server in the cluster. The ML service must load its model from the registry by alias, so that promotion is a registry operation, not a rebuild. Today, neither component is served at all. design.md 6.1 planned a Databricks Model Serving endpoint as the primary online path, with Minikube as a secondary copy. That endpoint would run against the shared Free Edition quota, and Lab 4 does not need it. So Minikube becomes the online serving path, and Databricks keeps data, training, the source registry and the LLM API.

## What Changes

- **ML service** (`/predict`, `/health/live`, `/health/ready`, `/metrics`):
  - a FastAPI container that loads `excess_return_quantiles@champion` from the MLflow server in the cluster;
  - the request carries the 13 features of a ticker and date;
  - the response has the five quantiles and the model version it was served by (in-cluster and Unity Catalog);
  - not ready until the model is loaded.
- **LLM service** (`/ask`, the same health and metrics endpoints):
  - a thin FastAPI container around the Lab 3 Q&A, configured from the same `rag.yml`;
  - it holds the MiniLM embedder and the index snapshot;
  - it calls Llama 3.3 70B on Databricks Foundation Model APIs over HTTP, so the LLM stays outside the cluster;
  - not ready until the index and the embedder are loaded;
  - it returns the citation checks from `improve-llm-evaluation`.
- **MLflow tracking server in the cluster:**
  - the official image, `--workers 1`, SQLite and artifacts on a persistent volume;
  - reachable as `http://mlflow:5000` by cluster DNS.
- **Registry mirror:**
  - an init container of the ML service copies the Unity Catalog version that carries the alias (default `champion`) into the cluster registry, with its lineage tags, and sets the same alias there;
  - promotion = `make promote` in Unity Catalog, then `kubectl rollout restart`;
  - Unity Catalog stays the source of truth.
- **Images** built from the repository inside Minikube, tagged with the git commit; a dirty tree is refused.
- **Kubernetes objects:**
  - a Deployment and a Service per component;
  - a ConfigMap from `rag.yml` and the serving settings;
  - a Secret with the Databricks host and token;
  - readiness and liveness probes;
  - a PersistentVolumeClaim for MLflow.
- **One command, `make up`:**
  - starts Minikube (4 GB, 2 CPUs) and builds the images;
  - creates the Secret from the local environment and applies the manifests;
  - waits until everything is ready and sends a smoke request to `/predict` and `/ask`;
  - the README states how long it takes.
- **Proofs kept in the README:**
  - the missing-model case (probe fails, no traffic);
  - promotion from v9 to v10 without a rebuild;
  - `kubectl get pods,svc`.
- **Docs:**
  - design.md 6.1: the real cluster topology replaces the Model Serving endpoint;
  - 6.2, 6.3 (measured serving latency), 6.4 (the Secret), 6.7 (serving cost: laptop, plus the LLM per request), 7.1 (the endpoint rejected), 7.3 (serving benchmarks), 7.4, 7.5;
  - the README section and the scorecard rows "Services containerized", "Services deployed with health contracts" and "One command brings the system up".

## Capabilities

### New Capabilities
- `model-serving`: the online forecast service, with its request and response contract, readiness tied to a loaded model, and the model chosen by registry alias.
- `filing-qa-service`: the online filing Q&A service, with its contract, readiness tied to a loaded index, and configuration from the Lab 3 file.
- `cluster-deployment`: images traceable to a commit, the Kubernetes objects, the tracking server in the cluster, the registry mirror, and the one-command bring-up.

### Modified Capabilities
<!-- none: filing-qa behavior is reused, not changed -->

## Impact

- **New code:**
  - `src/mlops_longterm_stock_prediction/serving/` (`ml_app.py`, `llm_app.py`, `registry_sync.py`, shared health and metrics);
  - a new top-level folder `deploy/` for everything that is not Python: the two Dockerfiles, the Kubernetes manifests (kustomize, built into `kubectl`) and the MLflow image patch if needed.

  No other new folders.
- **Dependencies:**
  - main: `fastapi`, `uvicorn`, `prometheus-client`;
  - the LLM image installs the `rag` group with CPU-only PyTorch for `linux/arm64`.
- **Makefile:** `up`, `down`, `images`, `smoke`.
- **Free Edition use:**
  - the mirror downloads model artifacts through the registry API, with no compute;
  - every `/ask` is one FMAPI call (about 0.012 DBU), so smoke and demo traffic to the LLM service stay at tens of requests.
- **Laptop:**
  - Docker Desktop and Minikube 1.33.1 must be installed (not present on 2026-12-07);
  - Minikube takes 4 GB of the 16 GB.
- **Depends on** `improve-llm-evaluation`, for the citation checks the LLM service returns.

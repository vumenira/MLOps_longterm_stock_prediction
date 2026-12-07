# Tasks

## 1. Spike: the laptop and the credentials

- [x] 1.1 Install Minikube 1.33.1 and start Docker Desktop with at least 6 GB for containers, then run `minikube start --memory 4096 --cpus 2 --kubernetes-version v1.30.0`. Verify that `kubectl get nodes` shows one Ready node. Record the versions in design.md 6.2.
- [x] 1.2 Create a personal access token with `databricks tokens create --lifetime-seconds 2592000 --comment minikube`. From a throwaway pod with `DATABRICKS_HOST` and `DATABRICKS_TOKEN`, list the model version for `champion` and download one Files API path. Verify both succeed, and record in design.md 6.4 whether Free Edition allows tokens and for how long; if not, apply the fallback of design Risks.
- [x] 1.3 Run `ghcr.io/mlflow/mlflow:v3.18.0` in Minikube with the server flags of design Decision 3. Verify that `curl http://mlflow:5000/health` from another pod returns OK, or that the patch image fixes an exit 132.

## 2. Service code

- [x] 2.1 Create `serving/common.py`: the readiness state and background loader with retry, the `/health/live` and `/health/ready` handlers, Prometheus middleware (request count by path and status, latency histogram), and commit and version info from the environment. Add tests with FastAPI's `TestClient` that ready is 503 before the loader succeeds and 200 after it, and that live is always 200. Verify that `make test` passes.
- [x] 2.2 Create `serving/ml_app.py` (design Decision 5): the request and response models from `FEATURES`, the model loaded by `models:/<name>@<alias>` with a self-test on its input example, the version and `uc_version` from the model version tags, 422 on a missing feature, and the served-version and prediction-error metrics. Add tests with a tiny `MomentumBaseline` logged to a local file-store MLflow:
  - a prediction with ordered quantiles;
  - 422 with the feature name;
  - not ready while the alias does not exist.

  Verify that `make test` passes.
- [x] 2.3 Create `serving/llm_app.py` (design Decision 9): snapshot download, `check_index_sha`, a test embedding, `/ask` with the citation checks, 422 for an unknown ticker without an LLM call, `/health/ready` with `config_sha`, `index_sha` and the prompt hashes, and the token, refusal and unknown-citation counters. Add tests with a stubbed client and a small snapshot fixture:
  - a stale `index_sha` gives 503 with both hashes;
  - an unknown ticker makes no call;
  - a refusal increments the counter.

  Verify that `make test` passes.
- [x] 2.4 Create `serving/registry_sync.py` (design Decision 4): read the Unity Catalog alias, skip if `uc_version` is already mirrored, otherwise download, log, register, copy the tags and set the alias; exit 0 with a warning when the alias is missing in Unity Catalog. Add tests against two local file-store registries: a first sync copies the tags and the alias, a second sync downloads nothing, and a missing alias exits 0. Verify that `make test` passes.
- [x] 2.5 Add `fastapi`, `uvicorn` and `prometheus-client` to the main dependencies. Verify that `make setup lint format-check test` passes and CI stays without PyTorch.

## 3. Images

- [x] 3.1 Write `deploy/ml.Dockerfile` and `deploy/llm.Dockerfile` (design Decision 7): CPU torch first in the LLM image, MiniLM fetched at build, `GIT_COMMIT` passed as a build argument and label. Add `make images`, which refuses a dirty tree and tags with `git rev-parse --short=12 HEAD`. Verify that `minikube image ls` shows both tags equal to the commit, and record the image sizes.

## 4. Kubernetes manifests

- [x] 4.1 Write `deploy/k8s/` (kustomize):
  - namespace `stocks`;
  - MLflow Deployment, Service and PVC;
  - ML service Deployment (init container `registry_sync`, probes, resources) and Service;
  - LLM service Deployment (an `emptyDir` for the snapshot, probes, resources) and Service;
  - the `serving-config` ConfigMap.

  Verify that `kubectl kustomize deploy/k8s` renders and `kubectl apply --dry-run=server` accepts it.
- [x] 4.2 Create the `rag-config` ConfigMap from `rag.yml` and the `databricks` Secret from the environment or `.env` (add `.env` to `.gitignore`). Verify that `git grep -i dapi` finds no token, and that `/health/ready` of the LLM service reports the same `config_sha` as `make eval` logs on this commit.

## 5. One command

- [x] 5.1 Add `make up`, `make smoke` and `make down` (design Decision 11), with a helper script in `scripts/`, that print the elapsed time. Verify on a fresh `minikube delete` and a clean clone in a temporary directory that `make up` ends with a successful `/predict` and `/ask`. Record the time and the three slowest steps.

## 6. Proofs

- [x] 6.1 Missing-model case: set `SERVING_ALIAS=missing` and restart. Verify, and keep the output for the README:
  - `/health/ready` returns 503;
  - `kubectl get pods` shows `0/1` ready;
  - `kubectl get endpoints ml-service` is empty;
  - a request through the Service fails.

  Then restore the alias. Do the same for the LLM service with a wrong snapshot path.
- [x] 6.2 Promotion without a rebuild:
  1. `make promote VERSION=10 REASON="Lab 4 alias demo"`;
  2. `kubectl rollout restart deployment/ml-service`;
  3. `/predict` reports `uc_version` 10 with the same image tag (`kubectl get deploy -o jsonpath` shows an unchanged image);
  4. promote back to 9 and restart.

  Verify that the outputs are kept for the README.
- [x] 6.3 Run `scripts/bench_serving.py` (300 `/predict`, 20 `/ask`, about 0.25 DBU) and `kubectl top pods`. Verify that p50, p95 and memory are recorded for design.md 6.3 and 7.3.

## 7. Documentation

- [x] 7.1 Update design.md:
  - 6.1: replace the deployment diagram and the platform paragraph with the real cluster topology (Appendix 3 template with our names);
  - 6.2: the serving rows and versions;
  - 6.3: measured serving latency;
  - 6.4: the Secret;
  - 6.7: serving cost (laptop 0 USD; `/ask` list price per request);
  - 7.1: the Model Serving endpoint rejected;
  - 7.3: the serving benchmarks;
  - 7.4 and 7.5.

  Verify that every number equals a recorded measurement.
- [x] 7.2 Add a README section "Serving on Minikube (Lab 4)":
  - prerequisites, `make up` and its time;
  - `kubectl get pods,svc`;
  - the missing-model and promotion outputs;
  - the request and response example.

  Add the scorecard rows "Services containerized", "Services deployed with health contracts" and "One command brings the system up". Verify that the commands run as written.

## 8. Integration

- [ ] 8.1 Run `make lint format-check test` and `openspec validate serve-on-minikube --strict`. Open a PR without Claude attribution. Verify that CI is green.

## Workflow follow-up

- Apply after `improve-llm-evaluation` is merged (the LLM service uses its citation checks).
- Archive after the PR is merged. `monitor-drift` builds on this deployment.

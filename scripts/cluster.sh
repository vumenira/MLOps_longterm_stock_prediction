#!/usr/bin/env bash
# Brings the serving system up on Minikube, checks it, or takes it down.
# Usage: scripts/cluster.sh up | smoke | bench | down | secret | manifests
set -euo pipefail

NAMESPACE=stocks
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=${TAG:-$(git -C "$ROOT" rev-parse --short=12 HEAD)}
ML_PORT=${ML_PORT:-18000}
LLM_PORT=${LLM_PORT:-18001}
STARTED=$(date +%s)
STEP_STARTED=$STARTED
TIMINGS=()

step() {
    local now
    now=$(date +%s)
    if [ -n "${STEP_NAME:-}" ]; then
        TIMINGS+=("$((now - STEP_STARTED))s  $STEP_NAME")
    fi
    STEP_NAME=$1
    STEP_STARTED=$now
    echo
    echo "==> $1"
}

report() {
    step ""
    echo "elapsed: $(($(date +%s) - STARTED))s"
    printf '  %s\n' "${TIMINGS[@]}"
}

start_minikube() {
    if minikube status --format '{{.Host}}' 2>/dev/null | grep -q Running; then
        echo "minikube already running"
    else
        minikube start --memory 4096 --cpus 2 --kubernetes-version v1.30.0
    fi
}

# The token comes from the environment, then the git-ignored .env (or ENV_FILE), and is
# created (30 days) with the Databricks CLI only when neither has one.
secret() {
    local env_file=${ENV_FILE:-$ROOT/.env}
    if [ -z "${DATABRICKS_TOKEN:-}" ] && [ -f "$env_file" ]; then
        set -a
        # shellcheck disable=SC1090
        . "$env_file"
        set +a
    fi
    if [ -z "${DATABRICKS_HOST:-}" ]; then
        DATABRICKS_HOST=$(cd "$ROOT" && uv run --no-dev python -c \
            'from databricks.sdk import WorkspaceClient; print(WorkspaceClient().config.host)')
    fi
    if [ -z "${DATABRICKS_TOKEN:-}" ]; then
        echo "no DATABRICKS_TOKEN: creating a 30-day personal access token, saved to $env_file"
        DATABRICKS_TOKEN=$(databricks tokens create --lifetime-seconds 2592000 \
            --comment minikube -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)["token_value"])')
        umask 077
        printf 'DATABRICKS_HOST=%s\nDATABRICKS_TOKEN=%s\n' "$DATABRICKS_HOST" "$DATABRICKS_TOKEN" > "$env_file"
    fi
    kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "$NAMESPACE" create secret generic databricks \
        --from-literal=DATABRICKS_HOST="$DATABRICKS_HOST" \
        --from-literal=DATABRICKS_TOKEN="$DATABRICKS_TOKEN" \
        --dry-run=client -o yaml | kubectl apply -f -
    kubectl -n "$NAMESPACE" create configmap rag-config \
        --from-file=rag.yml="$ROOT/src/mlops_longterm_stock_prediction/configs/rag.yml" \
        --dry-run=client -o yaml | kubectl apply -f -
}

manifests() {
    kubectl kustomize "$ROOT/deploy/k8s" | sed "s/:IMAGE_TAG\$/:$TAG/"
}

port_forward() {
    kubectl -n "$NAMESPACE" port-forward svc/ml-service "$ML_PORT":8000 >/dev/null 2>&1 &
    PF_ML=$!
    kubectl -n "$NAMESPACE" port-forward svc/llm-service "$LLM_PORT":8000 >/dev/null 2>&1 &
    PF_LLM=$!
    trap 'kill $PF_ML $PF_LLM 2>/dev/null || true' EXIT
    for _ in $(seq 1 30); do
        if curl -sf "localhost:$ML_PORT/health/live" >/dev/null \
            && curl -sf "localhost:$LLM_PORT/health/live" >/dev/null; then
            return
        fi
        sleep 1
    done
    echo "port-forward did not come up" >&2
    exit 1
}

smoke() {
    port_forward
    (cd "$ROOT" && uv run --no-dev python scripts/smoke.py \
        --ml "http://localhost:$ML_PORT" --llm "http://localhost:$LLM_PORT")
}

bench() {
    port_forward
    (cd "$ROOT" && uv run --no-dev python scripts/bench_serving.py \
        --ml "http://localhost:$ML_PORT" --llm "http://localhost:$LLM_PORT" "$@")
}

up() {
    step "minikube"
    start_minikube
    step "images (tag $TAG)"
    make -C "$ROOT" images
    step "namespace, Secret, ConfigMaps"
    secret
    step "kubectl apply"
    manifests | kubectl apply -f -
    step "rollout"
    for deployment in mlflow ml-service llm-service; do
        kubectl -n "$NAMESPACE" rollout status "deployment/$deployment" --timeout=600s
    done
    kubectl -n "$NAMESPACE" get pods,svc
    step "smoke"
    smoke
    report
}

down() {
    kubectl delete namespace "$NAMESPACE" --ignore-not-found --wait
    echo "namespace $NAMESPACE deleted; the cluster itself stays (minikube delete removes it)"
}

case "${1:-}" in
    up) up ;;
    smoke) smoke ;;
    bench) shift && bench "$@" ;;
    down) down ;;
    secret) secret ;;
    manifests) manifests ;;
    *)
        echo "usage: $0 up | smoke | bench | down | secret | manifests" >&2
        exit 2
        ;;
esac

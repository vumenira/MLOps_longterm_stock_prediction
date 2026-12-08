#!/usr/bin/env bash
# Brings the serving system up on Minikube, checks it, or takes it down.
# Usage: scripts/cluster.sh up | smoke | forward | bench | monitor | down | secret | manifests
set -euo pipefail

NAMESPACE=stocks
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TAG=${TAG:-$(git -C "$ROOT" rev-parse --short=12 HEAD)}
ML_PORT=${ML_PORT:-18000}
LLM_PORT=${LLM_PORT:-18001}
STARTED=$(date +%s)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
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
    # kubectl top (memory evidence in design.md 7.3).
    minikube addons enable metrics-server >/dev/null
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
        # Replace only the Databricks lines: .env may also hold the Telegram settings.
        if [ -f "$env_file" ]; then
            grep -v -E '^(export )?DATABRICKS_(HOST|TOKEN)=' "$env_file" > "$env_file.new" || true
        else
            : > "$env_file.new"
        fi
        printf 'DATABRICKS_HOST=%s\nDATABRICKS_TOKEN=%s\n' "$DATABRICKS_HOST" "$DATABRICKS_TOKEN" >> "$env_file.new"
        mv "$env_file.new" "$env_file"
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

env_value() {
    local name=$1 env_file=${ENV_FILE:-$ROOT/.env}
    if [ -n "${!name:-}" ]; then
        printf '%s' "${!name}"
    elif [ -f "$env_file" ]; then
        sed -n -E "s/^(export )?$name=//p" "$env_file" | tail -n 1 | sed -E "s/^[\"']//; s/[\"']\$//"
    fi
}

# Alertmanager delivers to Telegram when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
# are set (environment or .env); otherwise to a null receiver, with a warning.
alerting() {
    local dir=$ROOT/deploy/k8s/monitoring/alertmanager token chat
    token=$(env_value TELEGRAM_BOT_TOKEN)
    chat=$(env_value TELEGRAM_CHAT_ID)
    if [ -n "$chat" ] && ! [[ "$chat" =~ ^-?[0-9]+$ ]]; then
        echo "TELEGRAM_CHAT_ID must be the numeric chat id, not a @name: send the bot a message," >&2
        echo "then read \"chat\":{\"id\": ...} from https://api.telegram.org/bot<token>/getUpdates" >&2
        exit 1
    fi
    if [ -n "$token" ] && [ -n "$chat" ]; then
        # From a file, so the token never appears in the process list.
        (umask 077 && printf '%s' "$token" > "$TMP/token")
        kubectl -n "$NAMESPACE" create secret generic telegram \
            --from-file=token="$TMP/token" --dry-run=client -o yaml | kubectl apply -f -
        sed "s/__TELEGRAM_CHAT_ID__/$chat/" "$dir/alertmanager.yml" > "$TMP/alertmanager.yml"
        echo "alerts go to Telegram chat $chat"
    else
        cp "$dir/alertmanager-null.yml" "$TMP/alertmanager.yml"
        echo "WARNING: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set: alerts are delivered nowhere" >&2
    fi
    kubectl -n "$NAMESPACE" create secret generic alertmanager-config \
        --from-file=alertmanager.yml="$TMP/alertmanager.yml" \
        --from-file=telegram.tmpl="$dir/telegram.tmpl" \
        --dry-run=client -o yaml | kubectl apply -f -
    rm -f "$TMP/token" "$TMP/alertmanager.yml"
}

PROMETHEUS_IMAGE=prom/prometheus:v3.5.0

check_rules() {
    kubectl -n "$NAMESPACE" run promtool-check --rm -i --quiet --restart=Never \
        --image="$PROMETHEUS_IMAGE" --command -- \
        sh -c 'cat > /tmp/rules.yml && promtool check rules /tmp/rules.yml' \
        < "$ROOT/deploy/k8s/monitoring/rules.yml"
}

# Copies the exported reference and label store into the PVC monitoring-data,
# through a short-lived pod, and drops the cached reference predictions.
monitoring_data() {
    local dir=$ROOT/.cache/monitoring
    if [ ! -f "$dir/reference.parquet" ] || [ ! -f "$dir/labels.parquet" ]; then
        echo "WARNING: $dir is missing: run make export-monitoring, then make up; the drift job fails until then" >&2
        return
    fi
    kubectl -n "$NAMESPACE" delete pod monitoring-copy --ignore-not-found --wait
    kubectl -n "$NAMESPACE" run monitoring-copy --restart=Never --image=busybox:1.37 \
        --overrides='{"spec":{"volumes":[{"name":"d","persistentVolumeClaim":{"claimName":"monitoring-data"}}],"containers":[{"name":"c","image":"busybox:1.37","command":["sleep","600"],"volumeMounts":[{"name":"d","mountPath":"/monitoring"}]}]}}'
    kubectl -n "$NAMESPACE" wait pod/monitoring-copy --for=condition=Ready --timeout=180s
    for file in reference.parquet reference.json labels.parquet; do
        kubectl -n "$NAMESPACE" cp "$dir/$file" "monitoring-copy:/monitoring/$file"
    done
    kubectl -n "$NAMESPACE" exec monitoring-copy -- \
        sh -c 'rm -f /monitoring/reference_predictions_*.parquet; chmod -R a+rwX /monitoring; ls -l /monitoring'
    kubectl -n "$NAMESPACE" delete pod monitoring-copy --wait=false
}

manifests() {
    kubectl kustomize "$ROOT/deploy/k8s" | sed "s/:IMAGE_TAG\$/:$TAG/"
}

port_forward() {
    kubectl -n "$NAMESPACE" port-forward svc/ml-service "$ML_PORT":8000 >/dev/null 2>&1 &
    PF_ML=$!
    kubectl -n "$NAMESPACE" port-forward svc/llm-service "$LLM_PORT":8000 >/dev/null 2>&1 &
    PF_LLM=$!
    trap 'kill $PF_ML $PF_LLM 2>/dev/null || true; rm -rf "$TMP"' EXIT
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

# Port-forwards the dashboards until Ctrl-C.
monitor() {
    kubectl -n "$NAMESPACE" port-forward svc/grafana 3000:3000 >/dev/null 2>&1 &
    kubectl -n "$NAMESPACE" port-forward svc/prometheus 9090:9090 >/dev/null 2>&1 &
    kubectl -n "$NAMESPACE" port-forward svc/alertmanager 9093:9093 >/dev/null 2>&1 &
    kubectl -n "$NAMESPACE" port-forward svc/ml-service "$ML_PORT":8000 >/dev/null 2>&1 &
    trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$TMP"' EXIT
    echo "Grafana http://localhost:3000/d/drift  Prometheus http://localhost:9090"
    echo "Alertmanager http://localhost:9093  ML service http://localhost:$ML_PORT  (Ctrl-C stops)"
    wait
}

# Leaves both port-forwards running after the script exits (for the agent CLI).
forward() {
    port_forward
    trap 'rm -rf "$TMP"' EXIT
    echo "port-forwards left running: ml-service localhost:$ML_PORT (pid $PF_ML)," \
        "llm-service localhost:$LLM_PORT (pid $PF_LLM); make down stops them"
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
    step "alerting config, rule check"
    alerting
    check_rules
    step "kubectl apply"
    manifests | kubectl apply -f -
    step "monitoring data"
    monitoring_data
    step "rollout"
    # Alertmanager reads its Secret only at start.
    kubectl -n "$NAMESPACE" rollout restart deployment/alertmanager
    for deployment in mlflow ml-service llm-service pushgateway prometheus alertmanager grafana; do
        kubectl -n "$NAMESPACE" rollout status "deployment/$deployment" --timeout=600s
    done
    kubectl -n "$NAMESPACE" get pods,svc
    step "smoke"
    smoke
    report
}

down() {
    pkill -f "port-forward svc/(ml|llm)-service" 2>/dev/null || true
    kubectl delete namespace "$NAMESPACE" --ignore-not-found --wait
    echo "namespace $NAMESPACE deleted; the cluster itself stays (minikube delete removes it)"
}

case "${1:-}" in
    up) up ;;
    smoke) smoke ;;
    forward) forward ;;
    monitor) monitor ;;
    bench) shift && bench "$@" ;;
    down) down ;;
    secret) secret ;;
    manifests) manifests ;;
    *)
        echo "usage: $0 up | smoke | forward | bench | monitor | down | secret | manifests" >&2
        exit 2
        ;;
esac

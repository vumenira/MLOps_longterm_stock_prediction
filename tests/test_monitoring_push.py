from datetime import UTC, datetime

from prometheus_client import generate_latest

from mlops_longterm_stock_prediction.monitoring.push import JOB, build_registry, push

DECISION_5 = [
    "drift_feature_score",
    "drift_feature_detected",
    "drift_share",
    "drift_prediction_score",
    "drift_window_rows",
    "drift_labeled_rows",
    "drift_coverage",
    "drift_pinball_mean",
    "drift_window_end_timestamp_seconds",
    "drift_job_last_success_timestamp_seconds",
    "drift_model_uc_version",
]

METRICS = {
    "window_rows": 300.0,
    "labeled_rows": 120.0,
    "share": 0.077,
    "feature_score.ret_12m": 0.31,
    "feature_detected.ret_12m": 1.0,
    "prediction_score.q0.5": 0.2,
    "prediction_score.width_10_90": 0.1,
    "coverage.0.1": 0.2,
    "pinball_mean": 0.05,
}


def test_every_decision_5_metric_is_pushed_under_the_job():
    pushed = {}

    def fake_pusher(gateway, job, registry):
        pushed.update(gateway=gateway, job=job, text=generate_latest(registry).decode())

    end = datetime(2026, 12, 7, 12, 10, tzinfo=UTC)
    push("pushgateway:9091", build_registry(METRICS, end, end, 9), fake_pusher)

    assert (pushed["gateway"], pushed["job"]) == ("pushgateway:9091", JOB)
    names = {
        line.split("{")[0].split(" ")[0]
        for line in pushed["text"].splitlines()
        if not line.startswith("#")
    }
    assert names == set(DECISION_5)
    assert 'drift_feature_score{feature="ret_12m"} 0.31' in pushed["text"]
    assert 'drift_prediction_score{column="width_10_90"} 0.1' in pushed["text"]
    assert 'drift_coverage{quantile="0.1"} 0.2' in pushed["text"]
    (line,) = [
        line
        for line in pushed["text"].splitlines()
        if line.startswith("drift_window_end_timestamp_seconds ")
    ]
    assert float(line.split()[1]) == end.timestamp()


def test_small_window_pushes_only_counts_and_timestamps():
    end = datetime(2026, 12, 7, 12, 10, tzinfo=UTC)
    text = generate_latest(
        build_registry({"window_rows": 5.0, "labeled_rows": 0.0}, end, end, None)
    ).decode()

    assert "drift_feature_score" not in text
    assert "drift_window_rows 5.0" in text
    assert "drift_job_last_success_timestamp_seconds" in text

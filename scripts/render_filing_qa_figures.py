"""Render the filing_qa MLflow runs to PNGs in docs/img/.

The figures are drawn from the MLflow API, not captured from the UI.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from mlops_longterm_stock_prediction.rag.tracking import start_experiment

OUT = Path(__file__).parents[1] / "docs" / "img"
EVAL_RUNS = [
    "baseline_no_retrieval",
    "retrieval_only_k1",
    "retrieval_only_k3",
    "retrieval_only_k5",
    "retrieval_only_k10",
    "rag_k3",
    "rag_k5",
    "rag_k10",
]
DETAIL_RUN = "rag_k5"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def fmt(value, digits=3):
    if pd.isna(value):
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table_figure(
    rows: list[list[str]], header: list[str], title: str, note: str, widths
):
    fig, ax = plt.subplots(figsize=(sum(widths) * 1.1, 0.26 * (len(rows) + 2)))
    ax.axis("off")
    fractions = [w / sum(widths) for w in widths]
    table = ax.table(
        cellText=rows,
        colLabels=header,
        colWidths=fractions,
        loc="upper left",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(INK)
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#f3f3f3")
            cell.get_text().set_fontweight("bold")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, note, color=MUTED, fontsize=8)
    return fig


def runs_table(runs: pd.DataFrame, experiment: str):
    header = [
        "Run",
        "top_k",
        "hit_rate",
        "mrr",
        "answer_score",
        "p50 s",
        "p95 s",
        "list $",
        "commit",
    ]
    rows = []
    for name in EVAL_RUNS:
        r = runs[runs["tags.mlflow.runName"] == name].iloc[0]
        rows.append(
            [
                name,
                fmt(r["params.top_k"]),
                fmt(r["metrics.hit_rate"]),
                fmt(r["metrics.mrr"]),
                fmt(r["metrics.answer_score"]),
                fmt(r.get("metrics.answer.latency_p50_s"), 2),
                fmt(r.get("metrics.answer.latency_p95_s"), 2),
                fmt(r.get("metrics.cost_list_price_usd"), 3),
                str(r["tags.git_commit"])[:7],
            ]
        )
    note = f"Rendered from the MLflow API (experiment {experiment.rsplit('/', 1)[-1]}), not a UI capture."
    widths = [1.9, 0.6, 0.8, 0.7, 1.2, 0.6, 0.6, 0.7, 0.8]
    return table_figure(rows, header, "Filing Q&A evaluation runs", note, widths)


def sweep_chart(runs: pd.DataFrame):
    by_name = runs.set_index("tags.mlflow.runName")
    ks = [1, 3, 5, 10]
    hit = [by_name.loc[f"retrieval_only_k{k}", "metrics.hit_rate"] for k in ks]
    rag_ks = [3, 5, 10]
    score = [by_name.loc[f"rag_k{k}", "metrics.answer_score"] for k in rag_ks]
    baseline = by_name.loc["baseline_no_retrieval", "metrics.answer_score"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, hit, color=BLUE, lw=2, marker="o", ms=7, label="hit rate@k")
    ax.plot(rag_ks, score, color=ORANGE, lw=2, marker="o", ms=7, label="answer_score")
    ax.axhline(baseline, color=MUTED, lw=1, ls="--")
    ax.text(
        10,
        baseline + 0.015,
        f"no retrieval {baseline:.2f}",
        color=MUTED,
        ha="right",
        fontsize=9,
    )
    for x, y in zip(ks, hit, strict=True):
        ax.annotate(
            f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            color=INK,
            fontsize=9,
        )
    for x, y in zip(rag_ks, score, strict=True):
        ax.annotate(
            f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            color=INK,
            fontsize=9,
        )
    ax.set_xticks(ks)
    ax.set_xlabel("top_k", color=INK)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color=GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(
        "Retrieval and answer quality by top_k (36 questions)",
        loc="left",
        color=INK,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "Rendered from the MLflow API, not a UI capture.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def run_detail(runs: pd.DataFrame):
    r = runs[runs["tags.mlflow.runName"] == DETAIL_RUN].iloc[0]
    keys = sorted(c for c in r.index if c.startswith("params.") and pd.notna(r[c]))
    rows = [[k.removeprefix("params."), str(r[k])] for k in keys]
    artifacts = []
    client = mlflow.MlflowClient()
    stack = [""]
    while stack:
        for item in client.list_artifacts(r["run_id"], stack.pop() or None):
            (stack.append(item.path) if item.is_dir else artifacts.append(item.path))
    rows += [["artifact", path] for path in sorted(artifacts)]
    note = f"Run {r['run_id']} · rendered from the MLflow API, not a UI capture."
    return table_figure(
        rows,
        ["Parameter / artifact", "Value"],
        f"Run {DETAIL_RUN}: parameters and artifacts",
        note,
        [2.6, 4.4],
    )


def main() -> None:
    mlflow.set_tracking_uri("databricks")
    experiment = start_experiment()
    runs = mlflow.search_runs(experiment_names=[experiment])
    runs = runs[runs["status"] == "FINISHED"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fig in [
        ("filing_qa_runs.png", runs_table(runs, experiment)),
        ("filing_qa_sweep.png", sweep_chart(runs)),
        ("filing_qa_run_detail.png", run_detail(runs)),
    ]:
        fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(OUT / name)


if __name__ == "__main__":
    main()

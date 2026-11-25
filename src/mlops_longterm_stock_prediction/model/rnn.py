import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from mlops_longterm_stock_prediction.features.prices import PRICE_FEATURES
from mlops_longterm_stock_prediction.model.metrics import evaluate

SEQUENCE_FEATURES = [*PRICE_FEATURES, "pe_trailing", "revenue_growth_yoy", "net_margin"]


class _Network(nn.Module):
    def __init__(
        self, cell: str, n_features: int, hidden: int, dropout: float, n_out: int
    ):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output[:, -1])


class QuantileRNN:
    """GRU or LSTM over the last `sequence_length` days of features of a ticker,
    with one output per quantile, trained on the summed pinball loss.

    predict() builds each row's sequence from the rows of the same ticker in its
    input, so the input must contain the history before the rows to score."""

    needs_history = True
    input_columns = ("ticker", "date", *SEQUENCE_FEATURES)

    def __init__(self, quantiles: list[float], params: dict):
        self.quantiles = quantiles
        self.params = params

    def fit(
        self,
        train: pd.DataFrame,
        y: pd.Series,
        panel: pd.DataFrame,
        validation: pd.DataFrame,
    ) -> "QuantileRNN":
        p = self.params
        torch.manual_seed(p["seed"])
        torch.set_num_threads(p["threads"])
        torch.use_deterministic_algorithms(True)

        values = panel.loc[train.index, SEQUENCE_FEATURES]
        self.mean_ = values.mean().to_numpy()
        self.std_ = values.std().replace(0, 1).to_numpy()

        rows = train.iloc[:: p["train_stride"]]
        X = torch.tensor(self._sequences(panel, rows.index))
        target = torch.tensor(y.loc[rows.index].to_numpy(), dtype=torch.float32)
        tau = torch.tensor(self.quantiles, dtype=torch.float32)

        self.network_ = _Network(
            p["cell"],
            len(SEQUENCE_FEATURES),
            p["hidden"],
            p["dropout"],
            len(self.quantiles),
        )
        optimizer = torch.optim.Adam(
            self.network_.parameters(),
            lr=p["learning_rate"],
            weight_decay=p["weight_decay"],
        )
        generator = torch.Generator().manual_seed(p["seed"])

        best, best_state, waited = np.inf, None, 0
        self.history_ = []
        for epoch in range(p["max_epochs"]):
            self.network_.train()
            order = torch.randperm(len(X), generator=generator)
            for start in range(0, len(X), p["batch_size"]):
                batch = order[start : start + p["batch_size"]]
                diff = target[batch, None] - self.network_(X[batch])
                loss = torch.maximum(tau * diff, (tau - 1) * diff).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Early stopping on validation pinball loss; the test period is never used.
            score = evaluate(
                validation["label"],
                self._predict_rows(panel, validation.index),
                self.quantiles,
            )["pinball_mean"]
            self.history_.append(score)
            if score < best - 1e-6:
                best, waited = score, 0
                best_state = {
                    k: v.clone() for k, v in self.network_.state_dict().items()
                }
            else:
                waited += 1
                if waited >= p["patience"]:
                    break
        self.network_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_)) + 1
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._predict_rows(X, X.index)

    def _predict_rows(self, panel: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
        self.network_.eval()
        prepared = self._prepare(panel)
        out = []
        with torch.no_grad():
            for start in range(0, len(index), 4096):
                chunk = self._sequences(prepared, index[start : start + 4096])
                out.append(self.network_(torch.tensor(chunk)).numpy())
        raw = np.concatenate(out) if out else np.empty((0, len(self.quantiles)))
        return pd.DataFrame(
            np.sort(raw, axis=1), index=index, columns=[f"q{q}" for q in self.quantiles]
        )

    def _prepare(self, panel: pd.DataFrame) -> dict:
        """Per ticker: standardized features (NaN -> 0, the mean), left-padded with
        zeros so every row has a full window, and a sliding-window view over it."""
        length = self.params["sequence_length"]
        ordered = panel.sort_values(["ticker", "date"])
        scaled = (
            ordered[SEQUENCE_FEATURES].to_numpy(dtype=np.float64) - self.mean_
        ) / self.std_
        scaled = np.nan_to_num(scaled).astype(np.float32)
        pad = np.zeros((length - 1, scaled.shape[1]), np.float32)

        views, where = {}, {}
        tickers = ordered["ticker"].to_numpy()
        for ticker in np.unique(tickers):
            rows = np.flatnonzero(tickers == ticker)
            padded = np.vstack([pad, scaled[rows]])
            views[ticker] = sliding_window_view(padded, length, axis=0)
            where.update(
                zip(ordered.index[rows], zip([ticker] * len(rows), range(len(rows))))
            )
        return {"views": views, "where": where}

    def _sequences(self, prepared, index: pd.Index) -> np.ndarray:
        """(rows, sequence_length, features) for the given row labels."""
        if isinstance(prepared, pd.DataFrame):
            prepared = self._prepare(prepared)
        views, where = prepared["views"], prepared["where"]
        return np.stack(
            [views[t][i].T for t, i in (where[label] for label in index)]
        ).astype(np.float32)

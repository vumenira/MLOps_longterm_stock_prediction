import pandas as pd

REVENUE_TAG_PRIORITY = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": 0,
    "Revenues": 1,
}

FUNDAMENTAL_FEATURES = ["pe_trailing", "revenue_growth_yoy", "net_margin"]
STALE_AFTER = pd.Timedelta(days=450)


def fiscal_year_snapshots(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, filed): fiscal-year values known from that 10-K on."""
    fy = fundamentals[fundamentals["period"] == "FY"].assign(
        priority=lambda df: df["tag"].map(REVENUE_TAG_PRIORITY).fillna(0)
    )
    fy = fy.sort_values("priority").drop_duplicates(
        ["ticker", "metric", "period_end"], keep="first"
    )

    wide = fy.pivot_table(
        index=["ticker", "period_end"], columns="metric", values="value"
    ).reset_index()
    filed = fy.groupby(["ticker", "period_end"], as_index=False)["filed"].max()
    wide = wide.merge(filed, on=["ticker", "period_end"])
    wide = wide.sort_values(["ticker", "period_end"])
    wide["revenue_growth_yoy"] = wide.groupby("ticker")["revenue"].pct_change()
    wide["net_margin"] = wide["net_income"] / wide["revenue"]
    wide.columns.name = None

    return (
        wide[
            [
                "ticker",
                "filed",
                "period_end",
                "eps_diluted",
                "revenue_growth_yoy",
                "net_margin",
            ]
        ]
        .assign(filed=lambda df: pd.to_datetime(df["filed"]).astype("datetime64[ns]"))
        .sort_values(["ticker", "filed"])
        .reset_index(drop=True)
    )


def add_fundamentals(
    features: pd.DataFrame, prices: pd.DataFrame, snapshots: pd.DataFrame
) -> pd.DataFrame:
    """Add FUNDAMENTAL_FEATURES as known on each date (as-of join on filed)."""
    out = features.merge(
        prices[["ticker", "date", "close"]], on=["ticker", "date"], how="left"
    )
    out["date"] = out["date"].astype("datetime64[ns]")

    out = pd.merge_asof(
        out.sort_values("date"),
        snapshots.sort_values("filed"),
        left_on="date",
        right_on="filed",
        by="ticker",
        direction="backward",
        allow_exact_matches=False,
        tolerance=STALE_AFTER,
    )
    out["pe_trailing"] = out["close"] / out["eps_diluted"]

    return out.sort_values(["ticker", "date"]).reset_index(drop=True)[
        [*features.columns, *FUNDAMENTAL_FEATURES]
    ]


if __name__ == "__main__":
    from mlops_longterm_stock_prediction.features.prices import price_features
    from mlops_longterm_stock_prediction.universe import load_universe

    prices = pd.read_parquet("data_sample/silver_prices.parquet")
    fundamentals = pd.read_parquet("data_sample/silver_fundamentals.parquet")
    snapshots = fiscal_year_snapshots(fundamentals)
    print(snapshots[snapshots["ticker"] == "AAPL"].tail(3).to_string())

    features = add_fundamentals(
        price_features(prices, load_universe()["ticker"]), prices, snapshots
    )
    print(features[features["ticker"] == "AAPL"].tail(3).T)
    print(features[FUNDAMENTAL_FEATURES].describe().T[["count", "mean", "min", "max"]])

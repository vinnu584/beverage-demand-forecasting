"""Metrics and a rolling-origin backtest."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|y-p| / sum(y)."""
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / denom) if denom > 0 else float("nan")


def bias(y: np.ndarray, p: np.ndarray) -> float:
    """Total forecast / total actual - 1. Positive = over-forecast."""
    s = np.sum(y)
    return float(np.sum(p) / s - 1) if s > 0 else float("nan")


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "WAPE": wape(y, p),
        "MAE": float(np.mean(np.abs(y - p))),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "Bias": bias(y, p),
    }


def aggregate_wape(df: pd.DataFrame, pred_col: str, level: list[str]) -> float:
    """WAPE after summing actuals and forecasts to a coarser level (e.g. SKU x week)."""
    agg = df.groupby(level)[["qty", pred_col]].sum()
    return wape(agg["qty"].to_numpy(), agg[pred_col].to_numpy())


def rolling_backtest(
    df: pd.DataFrame,
    features: list[str],
    model_factories: dict[str, Callable[[], object]],
    test_weeks: list[int],
    min_history: int = 8,
) -> pd.DataFrame:
    """Expanding-window, one-week-ahead backtest.

    For each test week w: train on all weeks < w, forecast week w.
    Rows with fewer than `min_history` weeks of history are dropped from
    training (their lag features are mostly empty).
    """
    out = []
    usable = df[df["t"] >= min_history]
    for w in test_weeks:
        train = usable[usable["week"] < w]
        test = df[df["week"] == w].copy()
        for name, factory in model_factories.items():
            model = factory().fit(train, features)
            test[name] = model.predict(test)
        out.append(test)
    return pd.concat(out, ignore_index=True)


def summarise(bt: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    rows = []
    for m in model_names:
        r = {"model": m, **metrics(bt["qty"].to_numpy(), bt[m].to_numpy())}
        r["WAPE (SKU x week)"] = aggregate_wape(bt, m, ["sku", "week"])
        r["WAPE (total x week)"] = aggregate_wape(bt, m, ["week"])
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")


def occurrence_auc(y: np.ndarray, p_positive: np.ndarray) -> float:
    return float(roc_auc_score((np.asarray(y) > 0).astype(int), p_positive))

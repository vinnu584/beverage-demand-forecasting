"""Leakage-free feature engineering for one-week-ahead forecasting.

Rule: every feature for week t uses sales from weeks <= t-1 only.
Promotions and calendar events for week t are allowed because they are
planned in advance. Weather for week t is treated as a forecast input
(in production it would come from a weather forecast, not actuals).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EXTERNAL_COLS, KEY, PROMO_TYPES

LAGS = (1, 2, 3, 4, 8)
WINDOWS = (4, 8, 13)


def _grouped(df: pd.DataFrame, col: str):
    return df.groupby(KEY, sort=False)[col]


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(KEY + ["week"]).reset_index(drop=True).copy()
    g = _grouped(df, "qty")

    # Position in the year and in the series history
    df["week_of_year"] = df["week"] % 100
    df["t"] = df.groupby(KEY, sort=False).cumcount()

    # Lags (strictly past)
    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)

    # Rolling statistics on the shifted series, so week t never sees itself
    past = g.shift(1)
    df["_past"] = past
    gp = _grouped(df, "_past")
    df["_past_pos"] = (past > 0).astype(float).where(past.notna())
    gpos = _grouped(df, "_past_pos")
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = gp.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        df[f"roll_nz_rate_{w}"] = gpos.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["roll_std_8"] = gp.transform(lambda s: s.rolling(8, min_periods=2).std())
    df["roll_max_8"] = gp.transform(lambda s: s.rolling(8, min_periods=1).max())
    df["expanding_mean"] = gp.transform(lambda s: s.expanding().mean())

    # Mean size of an order when one happens (past only)
    pos_qty = df["_past"].where(df["_past"] > 0)
    df["_pos_qty"] = pos_qty
    df["mean_order_size"] = _grouped(df, "_pos_qty").transform(lambda s: s.expanding().mean())

    # Weeks since the last non-zero week
    def weeks_since(s: pd.Series) -> pd.Series:
        out = np.full(len(s), np.nan)
        last = None
        for i, v in enumerate(s.to_numpy()):
            out[i] = np.nan if last is None else i - last
            if v > 0:
                last = i
        return pd.Series(out, index=s.index)

    df["weeks_since_sale"] = g.transform(weeks_since)

    # Hierarchy signals: last week's total for the SKU and for the customer
    for level in ("sku", "customer"):
        tot = df.groupby([level, "week"])["qty"].sum().rename(f"{level}_total")
        tot = tot.groupby(level=0).shift(1).rename(f"{level}_total_lag1")
        df = df.merge(tot.reset_index(), on=[level, "week"], how="left")

    # Promotion context: next week's promo (planned) and last week's promo
    df = df.sort_values(KEY + ["week"]).reset_index(drop=True)
    gpr = _grouped(df, "promo_any")
    df["promo_prev"] = gpr.shift(1).fillna(0)
    df["promo_next"] = gpr.shift(-1).fillna(0)

    df = df.drop(columns=["_past", "_past_pos", "_pos_qty"])
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    base = (
        ["sku_code", "customer_code"]
        + [f"lag_{k}" for k in LAGS]
        + [f"roll_mean_{w}" for w in WINDOWS]
        + [f"roll_nz_rate_{w}" for w in WINDOWS]
        + ["roll_std_8", "roll_max_8", "expanding_mean", "mean_order_size", "weeks_since_sale"]
        + ["sku_total_lag1", "customer_total_lag1"]
        + list(PROMO_TYPES.values())
        + ["promo_any", "promo_prev", "promo_next"]
        + [c for c in EXTERNAL_COLS if c in df.columns]
    )
    return [c for c in base if c in df.columns]


def encode_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sku_code"] = df["sku"].astype("category").cat.codes
    df["customer_code"] = df["customer"].astype("category").cat.codes
    return df

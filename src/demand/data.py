"""Load the wide weekly exports and reshape them into a long panel.

Input format (one row per product x customer, one column per calendar week):

    sales.csv        SKU, HZ / Customer, Time series, KW02/2025 ... KW52/2025
    promotions.csv   SKU, HZ / Customer, Time series (promo type), KW01/2025 ... KW52/2025
    external.csv     week, date, temp_avg_c, ... (one row per week)

Output: one row per (sku, customer, week) with the sales quantity, promotion
flags for that week and the weekly external factors.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["sku", "customer"]
WEEK_RE = re.compile(r"^KW(\d{2})/(\d{4})$")

PROMO_TYPES = {
    "Promotion Schwach": "promo_weak",
    "Promotion Moderat": "promo_moderate",
    "Promotion Stark": "promo_strong",
    "Promotion National": "promo_national",
}

EXTERNAL_COLS = [
    "temp_avg_c",
    "sunshine_hours",
    "rainfall_mm",
    "is_holiday_week",
    "is_summer_holiday",
    "is_oktoberfest",
    "is_christmas",
    "is_easter",
    "days_to_next_holiday",
    "consumer_sentiment_zew",
    "inflation_pct",
]


def week_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if WEEK_RE.match(str(c))]


def week_index(label: str) -> int:
    """'KW07/2025' -> 202507 (sortable integer)."""
    m = WEEK_RE.match(label)
    if not m:
        raise ValueError(f"not a week label: {label!r}")
    return int(m.group(2)) * 100 + int(m.group(1))


def _melt(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    weeks = week_columns(df)
    df = df.rename(columns={"SKU": "sku", "HZ / Customer": "customer"})
    long = df.melt(
        id_vars=[c for c in ["sku", "customer", "Time series"] if c in df.columns],
        value_vars=weeks,
        var_name="week_label",
        value_name=value_name,
    )
    long["week"] = long["week_label"].map(week_index)
    return long


def load_sales(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    long = _melt(raw, "qty")
    long["qty"] = pd.to_numeric(long["qty"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return long[KEY + ["week", "week_label", "qty"]]


def load_promotions(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    long = _melt(raw, "flag")
    long["flag"] = (pd.to_numeric(long["flag"], errors="coerce").fillna(0) > 0).astype(int)
    long["promo_type"] = long["Time series"].map(PROMO_TYPES)
    long = long.dropna(subset=["promo_type"])
    wide = long.pivot_table(index=KEY + ["week"], columns="promo_type", values="flag", aggfunc="max", fill_value=0)
    for col in PROMO_TYPES.values():
        if col not in wide.columns:
            wide[col] = 0
    wide = wide[list(PROMO_TYPES.values())].reset_index()
    wide["promo_any"] = wide[list(PROMO_TYPES.values())].max(axis=1)
    return wide


def load_external(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw["week"] = raw["week"].map(week_index)
    cols = [c for c in EXTERNAL_COLS if c in raw.columns]
    return raw[["week"] + cols]


def build_panel(data_dir: Path) -> pd.DataFrame:
    """Join sales, promotions and external factors into one long panel."""
    data_dir = Path(data_dir)
    sales = load_sales(data_dir / "sales.csv")
    promos = load_promotions(data_dir / "promotions.csv")
    ext = load_external(data_dir / "external.csv")

    panel = sales.merge(promos, on=KEY + ["week"], how="left")
    promo_cols = list(PROMO_TYPES.values()) + ["promo_any"]
    panel[promo_cols] = panel[promo_cols].fillna(0).astype(int)
    panel = panel.merge(ext, on="week", how="left")
    panel = panel.sort_values(KEY + ["week"]).reset_index(drop=True)
    panel["sku"] = panel["sku"].astype(str)
    panel["customer"] = panel["customer"].astype(str)
    assert not panel.duplicated(KEY + ["week"]).any(), "duplicate panel keys"
    assert np.isfinite(panel["qty"]).all()
    return panel

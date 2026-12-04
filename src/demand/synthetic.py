"""Synthetic data generator with the same schema as the confidential exports.

The real project data cannot be shared. This module produces files with the
same columns and similar statistical character (intermittent demand, about
three quarters zero weeks, summer and December peaks, promotion uplift,
weather sensitivity) so the full pipeline can be run end to end.

No value in these files is derived from the real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROMO_LABELS = ["Promotion Schwach", "Promotion Moderat", "Promotion Stark", "Promotion National"]
PROMO_UPLIFT = {"Promotion Schwach": 1.3, "Promotion Moderat": 1.6, "Promotion Stark": 2.2, "Promotion National": 1.8}
CATEGORIES = ["Lager", "Wheat beer", "Alcohol-free", "Lemonade", "Cola mix", "Seasonal"]
HOLIDAY_WEEKS = [1, 16, 18, 21, 23, 33, 40, 44, 52]
PACKS = ["20x0.5 Bottle", "24x0.33 Bottle", "24x0.5 Can", "6x0.5 Bottle", "12x1.0 PET"]


def _labels(year: int, first: int, last: int) -> list[str]:
    return [f"KW{w:02d}/{year}" for w in range(first, last + 1)]


def make_external(year: int = 2025, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = np.arange(1, 53)
    dates = pd.to_datetime(f"{year}-01-06") + pd.to_timedelta((weeks - 1) * 7, unit="D")
    season = np.sin((weeks - 15) / 52 * 2 * np.pi)  # peaks mid-summer
    temp = 10 + 11 * season + rng.normal(0, 2.5, 52)
    sun = np.clip(30 + 25 * season + rng.normal(0, 8, 52), 2, None)
    rain = np.clip(rng.gamma(2.0, 9.0, 52), 0, None)
    holiday = np.isin(weeks, HOLIDAY_WEEKS).astype(int)
    ext = pd.DataFrame(
        {
            "week": _labels(year, 1, 52),
            "date": dates.strftime("%Y-%m-%d"),
            "temp_avg_c": temp.round(1),
            "sunshine_hours": sun.round(0),
            "rainfall_mm": rain.round(0),
            "is_holiday_week": holiday,
            "is_summer_holiday": ((weeks >= 31) & (weeks <= 36)).astype(int),
            "is_oktoberfest": ((weeks >= 38) & (weeks <= 40)).astype(int),
            "is_christmas": (weeks >= 51).astype(int),
            "is_easter": np.isin(weeks, [15, 16]).astype(int),
            "days_to_next_holiday": [7 * (min(h for h in HOLIDAY_WEEKS + [53] if h >= w) - w) for w in weeks],
            "consumer_sentiment_zew": (20 + np.cumsum(rng.normal(0, 3, 52))).round(1),
            "inflation_pct": (2.5 + np.cumsum(rng.normal(0, 0.1, 52))).round(2),
        }
    )
    return ext


def make_dataset(
    out_dir: Path,
    n_skus: int = 60,
    n_customers: int = 45,
    density: float = 0.55,
    year: int = 2025,
    seed: int = 7,
) -> dict[str, Path]:
    """Write sales.csv, promotions.csv and external.csv to `out_dir`."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = make_external(year, seed)
    sales_weeks = _labels(year, 2, 52)
    promo_weeks = _labels(year, 1, 52)
    widx = np.arange(2, 53)
    ext_s = ext.set_index("week").loc[sales_weeks]

    # Weekly market-level multiplier: season, weather, holidays, December stock-up
    temp_z = (ext_s["temp_avg_c"].to_numpy() - 10) / 10
    market = np.exp(0.25 * temp_z + 0.10 * ext_s["is_holiday_week"].to_numpy())
    market *= np.where(np.isin(widx, [50, 51]), 1.45, 1.0)
    market *= np.where(widx == 52, 0.45, 1.0)  # shops closed over Christmas

    skus = [
        f"{1000 + i} (Product {i:03d} {CATEGORIES[i % len(CATEGORIES)]} {PACKS[i % len(PACKS)]})" for i in range(n_skus)
    ]
    sku_scale = rng.lognormal(3.0, 0.9, n_skus)
    sku_temp = rng.normal(1.0, 0.5, n_skus)  # lemonades react more to heat than wheat beer
    customers = [f"C{j:03d}" for j in range(n_customers)]
    cust_scale = rng.lognormal(0.0, 0.8, n_customers)
    cust_freq = rng.beta(1.5, 3.0, n_customers)  # how often a customer orders

    sales_rows, promo_rows = [], []
    for i, sku in enumerate(skus):
        for j, cust in enumerate(customers):
            if rng.random() > density:
                continue
            # promotions: a few multi-week campaigns per series
            promo = np.zeros(52, dtype=int)
            label = rng.choice(PROMO_LABELS, p=[0.17, 0.6, 0.2, 0.03])
            for _ in range(rng.poisson(1.2)):
                start = rng.integers(0, 50)
                promo[start : start + rng.integers(1, 4)] = 1
            if promo.any():
                promo_rows.append([sku, cust, label, *promo.tolist()])
            p_s = promo[1:]  # align to sales weeks KW02..KW52

            weather = np.exp(0.25 * (sku_temp[i] - 1) * temp_z)
            # customers re-order on a rough cycle (every 1-6 weeks), plus random extra orders
            period = int(np.clip(round(1 / max(cust_freq[j], 0.05) / 1.2), 1, 6))
            phase = rng.integers(0, period)
            on_cycle = ((np.arange(51) + phase) % period) == 0
            p_order = np.where(on_cycle, 0.85, 0.05) * (1 + 0.6 * p_s) * np.sqrt(market)
            ordered = rng.random(51) < np.clip(p_order, 0, 0.97)
            size = sku_scale[i] * cust_scale[j] * market * weather
            size *= np.where(p_s == 1, PROMO_UPLIFT[label], 1.0)
            qty = ordered * size * rng.lognormal(0, 0.3, 51)
            # pack-based quantities like the source system (multiples of a case)
            qty = np.round(qty / 0.864) * 0.864
            sales_rows.append([sku, cust, "History", *np.round(qty, 3).tolist()])

    sales = pd.DataFrame(sales_rows, columns=["SKU", "HZ / Customer", "Time series", *sales_weeks])
    promos = pd.DataFrame(promo_rows, columns=["SKU", "HZ / Customer", "Time series", *promo_weeks])
    paths = {
        "sales": out_dir / "sales.csv",
        "promotions": out_dir / "promotions.csv",
        "external": out_dir / "external.csv",
    }
    sales.to_csv(paths["sales"], index=False)
    promos.to_csv(paths["promotions"], index=False)
    ext.to_csv(paths["external"], index=False)
    return paths

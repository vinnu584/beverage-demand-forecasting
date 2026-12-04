"""Run the full pipeline: panel -> features -> rolling backtest -> report.

    python scripts/run_backtest.py --data data/synthetic --out reports/synthetic

Volumes in the figures are indexed (mean weekly actual = 100), so the same
script can be run on confidential data without exposing absolute quantities.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demand.data import build_panel  # noqa: E402
from demand.evaluate import occurrence_auc, rolling_backtest, summarise  # noqa: E402
from demand.features import add_features, encode_ids, feature_columns  # noqa: E402
from demand.models import LGBMTweedie, MovingAverage, NaiveLastWeek, TwoStageLGBM  # noqa: E402

MODELS = {
    "Naive (last week)": NaiveLastWeek,
    "Moving average (4w)": lambda: MovingAverage(4),
    "Moving average (8w)": lambda: MovingAverage(8),
    "LightGBM (Tweedie)": LGBMTweedie,
    "LightGBM two-stage (hurdle)": TwoStageLGBM,
}
COLORS = ["#9aa5b1", "#7b8794", "#616e7c", "#e8590c", "#1c7ed6"]


def plot_wape(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    s = summary["WAPE"].sort_values(ascending=False)
    bars = ax.barh(s.index, s.to_numpy() * 100, color=[COLORS[list(MODELS).index(m)] for m in s.index])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xlabel("WAPE, product x customer x week (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, s.max() * 118)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weekly(bt: pd.DataFrame, path: Path) -> None:
    weekly = bt.groupby("week")[["qty", *MODELS]].sum()
    weekly = weekly / weekly["qty"].mean() * 100
    labels = [f"W{w % 100}" for w in weekly.index]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(labels, weekly["qty"], color="black", lw=2.5, marker="o", label="Actual")
    for m, c in [
        ("Moving average (8w)", COLORS[2]),
        ("LightGBM (Tweedie)", COLORS[3]),
        ("LightGBM two-stage (hurdle)", COLORS[4]),
    ]:
        ax.plot(labels, weekly[m], color=c, lw=1.8, marker=".", label=m)
    ax.set_ylabel("Total volume (index, mean actual = 100)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(model: LGBMTweedie, path: Path, top: int = 15) -> pd.Series:
    imp = pd.Series(model.model.feature_importance("gain"), index=model.features)
    imp = (imp / imp.sum()).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.to_numpy() * 100, color=COLORS[3])
    ax.set_xlabel("Share of total gain (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return imp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--out", type=Path, default=Path("reports/synthetic"))
    ap.add_argument("--test-weeks", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    panel = build_panel(args.data)
    df = encode_ids(add_features(panel))
    feats = feature_columns(df)
    weeks = sorted(df["week"].unique())
    test_weeks = weeks[-args.test_weeks :]

    bt = rolling_backtest(df, feats, MODELS, test_weeks)
    summary = summarise(bt, list(MODELS))

    # Occurrence quality of the hurdle classifier, trained up to the first test week
    train = df[(df["t"] >= 8) & (df["week"] < test_weeks[0])]
    test = df[df["week"].isin(test_weeks)]
    hurdle = TwoStageLGBM().fit(train, feats)
    auc = occurrence_auc(test["qty"].to_numpy(), hurdle.predict_proba(test))
    tweedie = LGBMTweedie().fit(train, feats)

    plot_wape(summary, args.out / "wape_by_model.png")
    plot_weekly(bt, args.out / "weekly_forecast_indexed.png")
    imp = plot_importance(tweedie, args.out / "feature_importance.png")

    best_base = summary.loc[[m for m in MODELS if not m.startswith("LightGBM")], "WAPE"].min()
    best = summary["WAPE"].min()
    info = {
        "panel_rows": int(len(panel)),
        "series": int(panel.groupby(["sku", "customer"]).ngroups),
        "zero_share": round(float((panel["qty"] == 0).mean()), 3),
        "features": len(feats),
        "test_weeks": [int(w) for w in test_weeks],
        "occurrence_auc": round(auc, 3),
        "wape_reduction_vs_best_baseline": round(float(1 - best / best_base), 3),
        "top_features": imp.sort_values(ascending=False).head(8).round(3).to_dict(),
    }
    summary.round(4).to_csv(args.out / "metrics.csv")
    (args.out / "summary.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

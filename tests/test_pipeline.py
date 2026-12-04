from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand.data import build_panel, week_index
from demand.evaluate import bias, rolling_backtest, wape
from demand.features import add_features, encode_ids, feature_columns
from demand.models import LGBMTweedie, MovingAverage, NaiveLastWeek, TwoStageLGBM
from demand.synthetic import make_dataset


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synthetic")
    make_dataset(d, n_skus=12, n_customers=10, seed=1)
    return d


@pytest.fixture(scope="module")
def panel(data_dir) -> pd.DataFrame:
    return build_panel(data_dir)


@pytest.fixture(scope="module")
def feats(panel) -> pd.DataFrame:
    return encode_ids(add_features(panel))


def test_week_index():
    assert week_index("KW07/2025") == 202507
    with pytest.raises(ValueError):
        week_index("2025-07")


def test_panel_shape_and_keys(panel):
    n_series = panel.groupby(["sku", "customer"]).ngroups
    assert len(panel) == n_series * 51  # KW02..KW52
    assert not panel.duplicated(["sku", "customer", "week"]).any()
    assert (panel["qty"] >= 0).all()
    assert set(panel["promo_any"].unique()) <= {0, 1}


def test_features_do_not_use_current_or_future_sales(panel):
    """Changing sales from week t onward must not change any feature at week t."""
    base = add_features(panel)
    cut = sorted(panel["week"].unique())[30]
    shocked = panel.copy()
    shocked.loc[shocked["week"] >= cut, "qty"] *= 17
    after = add_features(shocked)
    cols = [c for c in feature_columns(encode_ids(base)) if c not in ("sku_code", "customer_code")]
    mask = base["week"] == cut
    pd.testing.assert_frame_equal(
        base.loc[mask, cols].reset_index(drop=True),
        after.loc[mask, cols].reset_index(drop=True),
    )


def test_lag_1_is_previous_week(feats):
    s = feats.sort_values(["sku", "customer", "week"])
    first = s.groupby(["sku", "customer"]).head(5)
    g = first.groupby(["sku", "customer"])
    expected = g["qty"].shift(1)
    np.testing.assert_allclose(first["lag_1"].fillna(-1), expected.fillna(-1))


def test_target_not_in_features(feats):
    assert "qty" not in feature_columns(feats)
    assert not any(c.startswith("KW") for c in feature_columns(feats))


def test_two_stage_predictions_are_aligned_and_non_negative(feats):
    f = feature_columns(feats)
    weeks = sorted(feats["week"].unique())
    train = feats[(feats["t"] >= 8) & (feats["week"] < weeks[-2])]
    test = feats[feats["week"] >= weeks[-2]]
    m = TwoStageLGBM(n_estimators=30).fit(train, f)
    p = m.predict(test)
    assert p.shape == (len(test),)
    assert (p >= 0).all()
    np.testing.assert_allclose(p, m.predict_proba(test) * m.predict_size(test))
    assert ((m.predict_proba(test) >= 0) & (m.predict_proba(test) <= 1)).all()


def test_backtest_trains_only_on_past(feats):
    f = feature_columns(feats)
    weeks = sorted(feats["week"].unique())
    seen = []

    class Spy(NaiveLastWeek):
        def fit(self, train, features):
            seen.append(train["week"].max())
            return self

    test_weeks = weeks[-3:]
    bt = rolling_backtest(feats, f, {"spy": Spy}, test_weeks)
    assert all(mx < w for mx, w in zip(seen, test_weeks, strict=True))
    assert set(bt["week"]) == set(test_weeks)


def test_models_beat_nothing_and_run(feats):
    f = feature_columns(feats)
    weeks = sorted(feats["week"].unique())
    bt = rolling_backtest(
        feats,
        f,
        {"naive": NaiveLastWeek, "ma": lambda: MovingAverage(4), "lgb": lambda: LGBMTweedie(n_estimators=50)},
        weeks[-2:],
    )
    for m in ("naive", "ma", "lgb"):
        assert np.isfinite(wape(bt["qty"].to_numpy(), bt[m].to_numpy()))


def test_metrics():
    y = np.array([10.0, 0.0, 5.0])
    assert wape(y, y) == 0
    assert wape(y, np.zeros(3)) == pytest.approx(1.0)
    assert bias(y, y * 1.1) == pytest.approx(0.1)

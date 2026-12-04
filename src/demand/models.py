"""Forecasting models: simple baselines and LightGBM models.

All models share one interface: fit(train_df) and predict(df) -> np.ndarray
of expected quantity for each row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

CATEGORICAL = ["sku_code", "customer_code"]


class Baseline:
    name = "baseline"

    def fit(self, train: pd.DataFrame, features: list[str]) -> Baseline:
        return self


class NaiveLastWeek(Baseline):
    name = "Naive (last week)"

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["lag_1"].fillna(0).to_numpy()


class MovingAverage(Baseline):
    def __init__(self, window: int = 4):
        self.window = window
        self.name = f"Moving average ({window}w)"

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df[f"roll_mean_{self.window}"].fillna(0).to_numpy()


def _params(objective: str, seed: int, **extra) -> dict:
    p = dict(
        objective=objective,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        verbose=-1,
        seed=seed,
    )
    p.update(extra)
    return p


@dataclass
class LGBMTweedie:
    """Single model with a Tweedie loss: handles many zeros and skewed volumes."""

    n_estimators: int = 400
    variance_power: float = 1.3
    seed: int = 42
    name: str = "LightGBM (Tweedie)"
    model: lgb.Booster | None = field(default=None, repr=False)
    features: list[str] = field(default_factory=list, repr=False)

    def fit(self, train: pd.DataFrame, features: list[str]) -> LGBMTweedie:
        self.features = features
        ds = lgb.Dataset(train[features], train["qty"], categorical_feature=[c for c in CATEGORICAL if c in features])
        params = _params("tweedie", self.seed, tweedie_variance_power=self.variance_power)
        self.model = lgb.train(params, ds, num_boost_round=self.n_estimators)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(df[self.features]), 0, None)


@dataclass
class TwoStageLGBM:
    """Hurdle model.

    Stage 1: classifier for P(qty > 0).
    Stage 2: regressor for log(qty) trained on positive weeks only.
    Expected quantity = P(qty > 0) * E[qty | qty > 0], computed for every row,
    so the two stages are always aligned row by row.
    """

    n_estimators: int = 300
    seed: int = 42
    name: str = "LightGBM two-stage (hurdle)"
    clf: lgb.Booster | None = field(default=None, repr=False)
    reg: lgb.Booster | None = field(default=None, repr=False)
    smearing: float = 1.0
    features: list[str] = field(default_factory=list, repr=False)

    def fit(self, train: pd.DataFrame, features: list[str]) -> TwoStageLGBM:
        self.features = features
        cats = [c for c in CATEGORICAL if c in features]
        y_pos = (train["qty"] > 0).astype(int)
        self.clf = lgb.train(
            _params("binary", self.seed),
            lgb.Dataset(train[features], y_pos, categorical_feature=cats),
            num_boost_round=self.n_estimators,
        )
        pos = train[train["qty"] > 0]
        y_log = np.log1p(pos["qty"])
        self.reg = lgb.train(
            _params("regression", self.seed),
            lgb.Dataset(pos[features], y_log, categorical_feature=cats),
            num_boost_round=self.n_estimators,
        )
        # Duan smearing: corrects the downward bias of back-transforming a log model
        resid = y_log - self.reg.predict(pos[features])
        self.smearing = float(np.mean(np.exp(resid)))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(df[self.features])

    def predict_size(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(np.exp(self.reg.predict(df[self.features])) * self.smearing - 1.0, 0, None)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df) * self.predict_size(df)

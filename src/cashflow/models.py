"""Forecasting models. Each one fits on feature rows and predicts log-flows."""
# lightgbm must be imported before torch on macOS: both ship an OpenMP runtime, and loading torch's first crashes.
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from .features import FEATURES


class SeasonalNaive:
    """Same business-day position last month; the 20-day average if unknown."""
    name = "Seasonal naive"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SeasonalNaive":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["same_pos_1m"].fillna(X["level_20"]).to_numpy()


class MovingAverage:
    """Average of the last 20 business days."""
    name = "20-day average"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["level_20"].to_numpy()


class GradientBoosting:
    name = "Gradient boosting"

    def __init__(self, seed: int = 0):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03,
                                               max_leaf_nodes=15, min_samples_leaf=20,
                                               l2_regularization=1.0, random_state=seed)

    def fit(self, X, y):
        self.m.fit(X[FEATURES], y)
        return self

    def predict(self, X):
        return self.m.predict(X[FEATURES])


class LightGBM:
    """LightGBM with settings close to the scikit-learn model, so the comparison is about the library."""
    name = "LightGBM"

    def __init__(self, seed: int = 0):
        self.m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=20, reg_lambda=1.0, subsample=0.9,
                                   subsample_freq=1, colsample_bytree=0.9, random_state=seed,
                                   verbose=-1)

    def fit(self, X, y):
        self.m.fit(X[FEATURES], y)
        return self

    def predict(self, X):
        return self.m.predict(X[FEATURES])


class LightGBMDetrended(LightGBM):
    """Learns log(flow) - log(20-day level), i.e. the calendar effect rather than the level itself.
    Trees cannot extrapolate: when flows grow beyond the training range, predicting the gap avoids the ceiling."""
    name = "LightGBM (detrended)"

    def fit(self, X, y):
        self.m.fit(X[FEATURES], y - X["level_20"].to_numpy())
        return self

    def predict(self, X):
        return self.m.predict(X[FEATURES]) + X["level_20"].to_numpy()


class MLP:
    """Small PyTorch network on the same features (standardised, missing values filled)."""
    name = "PyTorch MLP"

    def __init__(self, seed: int = 0, epochs: int = 300):
        self.seed, self.epochs = seed, epochs

    def _prep(self, X):
        Z = X[FEATURES].copy()
        for c in ("same_pos_1m", "same_pos_12m"):
            Z[c + "_missing"] = Z[c].isna().astype(float)
            Z[c] = Z[c].fillna(Z["level_20"])
        Z = pd.get_dummies(Z, columns=["dow", "month"], dtype=float)
        return Z.reindex(columns=self.cols, fill_value=0.0) if hasattr(self, "cols") else Z

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        Z = self._prep(X)
        self.cols = list(Z.columns)
        a = Z.to_numpy(np.float32)
        self.mu, self.sd = a.mean(0), a.std(0) + 1e-6
        self.ymu, self.ysd = float(y.mean()), float(y.std())
        xt = torch.tensor((a - self.mu) / self.sd)
        yt = torch.tensor(((y - self.ymu) / self.ysd).astype(np.float32))[:, None]
        self.net = nn.Sequential(nn.Linear(xt.shape[1], 64), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-3)
        loss_fn = nn.HuberLoss(delta=1.0)
        g = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(xt), generator=g).split(256):
                opt.zero_grad()
                loss_fn(self.net(xt[idx]), yt[idx]).backward()
                opt.step()
        return self

    def predict(self, X):
        a = self._prep(X).to_numpy(np.float32)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor((a - self.mu) / self.sd)).numpy()[:, 0]
        return out * self.ysd + self.ymu


def all_models(seed: int = 0):
    return [SeasonalNaive(), MovingAverage(), GradientBoosting(seed), MLP(seed)]

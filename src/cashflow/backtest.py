"""Rolling-origin backtest: refit at each origin, forecast the next 20 business days.

Training rows for an origin only use targets already observed at that origin, so no
future information leaks into the fit.
"""
import numpy as np
import pandas as pd

from .features import HORIZON, make_rows
from .models import all_models


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error: total absolute error / total actual."""
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def backtest(series: pd.Series, test_days: int = 250, step: int = HORIZON,
             seed: int = 0, models=None) -> pd.DataFrame:
    dates = series.index
    all_rows = make_rows(series, dates[60:-1], dates)  # origins with 60 days of history
    all_rows["y"] = np.log(series.reindex(all_rows["target_date"]).to_numpy())
    first_test = len(dates) - test_days
    origins = dates[first_test - 1:-1:step]
    out = []
    for t in origins:
        train = all_rows[all_rows["target_date"] <= t]
        test = all_rows[all_rows["origin"] == t]
        for m in (models or all_models(seed)):
            m.fit(train, train["y"].to_numpy())
            out.append(test.assign(model=m.name, pred=m.predict(test))[
                ["origin", "target_date", "h", "model", "y", "pred"]])
    res = pd.concat(out, ignore_index=True)
    res["actual"], res["forecast"] = np.exp(res["y"]), np.exp(res["pred"])
    return res


def scores(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby("model")
    return pd.DataFrame({
        "MAE ($bn)": g.apply(lambda d: np.abs(d.actual - d.forecast).mean() / 1000),
        "WAPE": g.apply(lambda d: wape(d.actual.to_numpy(), d.forecast.to_numpy())),
        "n": g.size(),
    }).sort_values("WAPE")

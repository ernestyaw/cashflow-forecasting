"""Flag days whose flow is far from the forecast, using a robust z-score.

Residual = log(actual / forecast). The scale is the median absolute deviation (MAD), so a
few huge days don't hide the others. |z| > 3.5 is the usual cut-off for robust z-scores.
"""
import numpy as np
import pandas as pd


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 0 else 1.0)


def flag(res: pd.DataFrame, model: str = "Gradient boosting", h: int | None = None,
         threshold: float = 3.5) -> pd.DataFrame:
    """One row per target date: the shortest-horizon forecast of that date, with its z-score."""
    r = res[res["model"] == model]
    r = r[r["h"] == h] if h else r.sort_values("h").groupby("target_date").head(1)
    r = r.assign(resid=np.log(r["actual"] / r["forecast"]))
    r = r.assign(z=robust_z(r["resid"].to_numpy()))
    return r[r["z"].abs() > threshold].sort_values("z", key=np.abs, ascending=False)

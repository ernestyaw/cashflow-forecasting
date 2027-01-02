"""Drift checks: has the input data moved away from what the model was trained on, and is the error growing?"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Bins come from the quantiles of the training data.
    Rule of thumb: < 0.1 stable, 0.1 to 0.25 moderate shift, > 0.25 large shift."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant feature, e.g. a 0/1 flag: compare the two shares directly
        edges = np.array([-np.inf, np.median(e), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def feature_drift(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """PSI and Kolmogorov-Smirnov p-value for each feature, largest shift first."""
    out = []
    for f in features:
        tr, te = train[f].dropna().to_numpy(float), test[f].dropna().to_numpy(float)
        out.append({"feature": f, "psi": psi(tr, te),
                    "ks_pvalue": float(ks_2samp(tr, te).pvalue) if len(tr) and len(te) else np.nan,
                    "train_mean": float(tr.mean()), "test_mean": float(te.mean())})
    return pd.DataFrame(out).sort_values("psi", ascending=False).reset_index(drop=True)


def error_by_origin(res: pd.DataFrame, model: str) -> pd.DataFrame:
    """WAPE of each 20-day forecast block, in time order: a rising line means the live error is drifting."""
    r = res[res.model == model]
    g = r.groupby("origin")
    return pd.DataFrame({"wape": g.apply(lambda d: float(np.abs(d.actual - d.forecast).sum()
                                                         / d.actual.abs().sum()))}).reset_index()

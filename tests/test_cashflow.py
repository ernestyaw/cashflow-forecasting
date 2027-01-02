import numpy as np
import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from cashflow.anomalies import robust_z
from cashflow.backtest import backtest, wape
from cashflow.data import build_daily
from cashflow.drift import psi
from cashflow.features import calendar, make_rows
from cashflow.models import (
    GradientBoosting,
    LightGBM,
    LightGBMDetrended,
    MovingAverage,
    SeasonalNaive,
)

BD = CustomBusinessDay(calendar=USFederalHolidayCalendar())


def synthetic(n=400, seed=0):
    """Fake flows with a payday spike on the 3rd and a mid-month tax day."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq=BD)
    cal = calendar(dates)
    y = 20_000 + 30_000 * cal["ss_3rd"] + 15_000 * cal["on_or_after_15"]
    return pd.Series(y.to_numpy() * rng.lognormal(0, 0.05, n), index=dates)


def test_calendar_flags_known_days():
    dates = pd.date_range("2026-12-01", "2026-12-31", freq=BD)
    c = calendar(dates)
    assert c.loc["2026-12-03", "ss_3rd"] == 1  # Thursday 3rd
    assert c.loc["2026-12-15", "on_or_after_15"] == 1
    assert c.loc[["2026-12-09", "2026-12-16", "2026-12-23"], "ss_wednesday"].eq(1).all()
    assert c.loc["2026-12-02", "ss_wednesday"] == 0  # first Wednesday: no payment
    assert c.loc["2026-12-28", "after_long_gap"] == 1  # Monday after Christmas Friday


def test_payment_moves_back_when_3rd_is_weekend():
    dates = pd.date_range("2027-04-01", "2027-04-30", freq=BD)  # 3 April 2027 is a Saturday
    c = calendar(dates)
    assert c.loc["2027-04-02", "ss_3rd"] == 1
    assert c["ss_3rd"].sum() == 1


def test_features_never_use_the_future():
    s = synthetic()
    t = s.index[200]
    rows = make_rows(s, pd.DatetimeIndex([t]), s.index)
    changed = s.copy()
    changed[changed.index > t] *= 100  # wreck everything after the origin
    rows2 = make_rows(changed, pd.DatetimeIndex([t]), s.index)
    cols = ["same_pos_1m", "same_pos_12m", "level_20", "level_60"]
    pd.testing.assert_frame_equal(rows[cols], rows2[cols])


def test_backtest_trains_only_on_the_past():
    s = synthetic()
    seen = []

    class Spy(MovingAverage):
        name = "spy"

        def fit(self, X, y):
            seen.append(X["target_date"].max())
            return self

    res = backtest(s, test_days=60, models=[Spy()])
    origins = sorted(res["origin"].unique())
    assert len(origins) == len(seen)
    assert all(last <= o for last, o in zip(seen, origins))
    assert (res["target_date"] > res["origin"]).all()


def test_model_beats_baselines_on_calendar_driven_flows():
    res = backtest(synthetic(), test_days=60,
                   models=[SeasonalNaive(), MovingAverage(), GradientBoosting()])
    score = {m: wape(d.actual.to_numpy(), d.forecast.to_numpy()) for m, d in res.groupby("model")}
    assert score["Gradient boosting"] < min(score["Seasonal naive"], score["20-day average"])


def test_wape_and_robust_z():
    assert wape(np.array([100.0, 100.0]), np.array([90.0, 120.0])) == pytest.approx(0.15)
    z = robust_z(np.r_[np.zeros(50), 0.1 * np.arange(-5, 5), 10.0])
    assert z[-1] > 3.5 and np.abs(z[:-1]).max() < 3.5


def test_build_daily_drops_subtotals_and_debt():
    raw = pd.DataFrame({
        "record_date": ["2024-01-02"] * 5,
        "account_type": ["Treasury General Account (TGA)"] * 4
        + ["Treasury General Account Total Deposits"],
        "transaction_type": ["Deposits"] * 5,
        "transaction_catg": ["Taxes", "Public Debt Cash Issues (Table IIIB)",
                             "Sub-Total Deposits", "Fees", None],
        "transaction_today_amt": ["100", "500", "105", "5", "605"],
    })
    d = build_daily(raw)
    assert d.loc["2024-01-02", "deposits"] == 105  # 605 total - 500 debt
    assert d.loc["2024-01-02", "detail_deposits"] == 605  # subtotal not double counted


def test_psi_is_zero_for_same_data_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.25
    flags = np.array([0] * 900 + [1] * 100)
    assert psi(flags, flags) < 0.01  # works on 0/1 flags too


def test_lightgbm_beats_baseline_and_detrended_follows_a_new_level():
    s = synthetic()
    r = backtest(s, test_days=60, models=[SeasonalNaive(), LightGBM(), LightGBMDetrended()])
    w = {m: wape(d.actual.to_numpy(), d.forecast.to_numpy()) for m, d in r.groupby("model")}
    assert w["LightGBM"] < w["Seasonal naive"]
    # Flows grow steadily past the training range: trees cannot extrapolate, the detrended model can.
    grown = s * np.exp(np.linspace(0, 1.0, len(s)))
    r = backtest(grown, test_days=60, models=[LightGBM(), LightGBMDetrended()])
    w = {m: wape(d.actual.to_numpy(), d.forecast.to_numpy()) for m, d in r.groupby("model")}
    assert w["LightGBM (detrended)"] < w["LightGBM"]

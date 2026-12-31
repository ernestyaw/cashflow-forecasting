"""Features for forecasting a daily flow h business days after a forecast origin.

Every feature for target date D seen from origin t uses only data up to t, so the same
code runs in the backtest and in production. Rows are (origin, horizon) pairs.
"""
import numpy as np
import pandas as pd

HORIZON = 20  # about one month of business days


def calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features of business dates (one row per date, in order)."""
    dates = pd.DatetimeIndex(dates)
    s = pd.Series(dates, index=dates)
    month = dates.to_period("M")
    bd_of_month = s.groupby(month).cumcount().to_numpy()
    bd_in_month = s.groupby(month).transform("count").to_numpy()
    dom = dates.day.to_numpy()

    def first_on_or_after(day: int) -> np.ndarray:
        on = pd.Series(dom >= day, index=dates)
        return (on & ~on.groupby(month).shift(1, fill_value=False)).to_numpy()

    def last_on_or_before(day: int) -> np.ndarray:
        on = pd.Series(dom <= day, index=dates)
        return (on & ~on.groupby(month).shift(-1, fill_value=False)).to_numpy()

    wed_rank = pd.Series(dates.day_of_week == 2, index=dates).groupby(month).cumsum().to_numpy()
    prev_gap = np.r_[1, np.diff(dates.values).astype("timedelta64[D]").astype(int)]
    m = dates.month.to_numpy()
    tax15 = first_on_or_after(15)
    return pd.DataFrame({
        "dow": dates.day_of_week,
        "dom": dom,
        "month": m,
        "bd_of_month": bd_of_month,
        "bd_to_month_end": bd_in_month - 1 - bd_of_month,
        "first_bd": bd_of_month == 0,
        "on_or_after_15": tax15,
        "ss_3rd": last_on_or_before(3),  # Social Security paid on the 3rd (earlier if weekend)
        "ss_wednesday": (dates.day_of_week == 2) & np.isin(wed_rank, [2, 3, 4]),
        "after_long_gap": prev_gap > 3,  # first day after a holiday weekend
        "quarterly_tax_day": tax15 & np.isin(m, [1, 4, 6, 9, 12]),
        "april_tax_day": tax15 & (m == 4),
    }, index=dates).astype(float)


def make_rows(series: pd.Series, origins: pd.DatetimeIndex, future: pd.DatetimeIndex,
              horizon: int = HORIZON) -> pd.DataFrame:
    """Feature rows for every (origin, h) pair with h = 1..horizon.

    series: known history (business dates). future: all business dates, past and future,
    used to place target dates. Returns features plus 'origin', 'target_date', 'h'.
    """
    all_dates = pd.DatetimeIndex(future)
    cal = calendar(all_dates)
    pos = pd.Series(np.arange(len(all_dates)), index=all_dates)
    log_y = np.log(series)
    by_month = {p: list(g) for p, g in pd.Series(all_dates, index=all_dates)
                .groupby(all_dates.to_period("M"))}
    rows = []
    for t in origins:
        hist = log_y[:t]
        last20, last60 = hist.iloc[-20:].mean(), hist.iloc[-60:].mean()
        i = pos[t]
        for h in range(1, horizon + 1):
            if i + h >= len(all_dates):
                break
            d = all_dates[i + h]
            r = cal.loc[d].to_dict()
            # same business-day-of-month position, 1 and 12 months earlier, if already known
            for k, name in ((1, "same_pos_1m"), (12, "same_pos_12m")):
                c = by_month.get(d.to_period("M") - k, [])
                j = int(min(r["bd_of_month"], len(c) - 1)) if len(c) else -1
                r[name] = hist.get(c[j], np.nan) if j >= 0 and c[j] <= t else np.nan
            r.update(level_20=last20, level_60=last60, h=h, origin=t, target_date=d)
            rows.append(r)
    return pd.DataFrame(rows)


FEATURES = ["dow", "dom", "month", "bd_of_month", "bd_to_month_end", "first_bd",
            "on_or_after_15", "ss_3rd", "ss_wednesday", "after_long_gap",
            "quarterly_tax_day", "april_tax_day", "same_pos_1m", "same_pos_12m",
            "level_20", "level_60", "h"]

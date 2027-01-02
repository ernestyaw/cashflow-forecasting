# Daily cash-flow forecasting & anomaly detection on US Treasury data

A treasury team needs to know how much cash will come in and go out over the next few weeks, and which days
look wrong. This project does both on **real public data**: the daily cash flows of the US Treasury's main
account (the Treasury General Account), from the *Daily Treasury Statement*.

- **Forecast** daily deposits and withdrawals **1 to 20 business days ahead** (about one month).
- **Compare** gradient boosting and a PyTorch neural network with two simple baselines, in an honest
  rolling backtest.
- **Flag unusual days** and show the line item behind each one.

## Results

Test period: the last 250 business days (31 Dec 2025 to 29 Dec 2026). The models are refit every 20 business days
and only ever see data that was known on the day the forecast was made. Mean ± standard deviation over 3 seeds.

| Model | Withdrawals WAPE | Withdrawals MAE | Deposits WAPE | Deposits MAE |
|---|---|---|---|---|
| **Gradient boosting** (scikit-learn) | **18.5% ± 0.2** | **$6.2bn** | **17.8% ± 0.1** | **$4.7bn** |
| PyTorch MLP | 28.0% ± 1.8 | $9.4bn | 20.6% ± 1.8 | $5.4bn |
| 20-day average | 52.9% | $17.9bn | 52.2% | $13.7bn |
| Seasonal naive (same day last month) | 60.2% | $20.3bn | 63.2% | $16.6bn |

*WAPE = total absolute error / total actual flow. MAE = mean absolute error per day. A typical day moves
about $18bn in each direction, with peaks above $150bn.*

![Forecast error by model](results/wape_by_model.png)
![Forecast vs actual, withdrawals](results/forecast_withdrawals.png)

**What drives the accuracy:** the US Treasury's cash flows follow the calendar. Social Security is paid on the
3rd and on the 2nd, 3rd and 4th Wednesdays, taxes arrive around the 15th and at quarterly deadlines, and big
payments cluster at month ends. A model that knows these dates cuts the error by about two thirds compared with
the baselines. The neural network learns the same patterns but is less stable on 1,000 days of data.

## Anomalies

Each day's forecast error is turned into a robust z-score (median and median absolute deviation, so a few huge
days don't hide the others). Days with |z| > 3.5 are flagged, with the largest line item of that day.
Full list: [`results/anomalies.csv`](results/anomalies.csv). Examples:

| Date | Flow | Actual | Forecast | Largest line item that day |
|---|---|---|---|---|
| 2026-06-29 | Withdrawals | $50.1bn | $18.5bn | DHS – Customs & Border Protection: $35.5bn |
| 2026-07-23 | Deposits | $25.9bn | $6.8bn | DHS – Customs duties, taxes and fees: $17.4bn |
| 2026-07-02 / 07-03 | Withdrawals | $50.0bn / $6.6bn | $18.3bn / $40.1bn | Social Security paid on the 2nd, because the 3rd was a federal holiday |

The last row shows a real limit. 3 July 2026 was a federal holiday (Independence Day observed), so benefits were
paid on the 2nd. The Treasury still published a statement on the 3rd, so the model treated it as a normal business
day and expected the payment then.

## LightGBM, SHAP, drift and MLflow

A second study on the same rolling backtest ([`scripts/ml_extras.py`](scripts/ml_extras.py)), mean ± standard deviation
over 3 seeds:

| Model | Withdrawals WAPE | Deposits WAPE |
|---|---|---|
| Gradient boosting (scikit-learn) | 18.5% ± 0.2 | **17.8% ± 0.1** |
| LightGBM | 18.0% ± 0.1 | 17.9% ± 0.0 |
| **LightGBM, detrended** | **17.7% ± 0.1** | 18.1% ± 0.2 |

**LightGBM vs scikit-learn.** With the same settings, the two libraries are within half a point of each other. The
library is not what drives accuracy here, the features are.

**What the model relies on (SHAP).** Withdrawals are driven first by the Social Security Wednesdays, then by the
position in the month. Deposits are driven by the day of the week and the same day last year. The explanation matches
how the Treasury calendar works, which is a good sign that the model learned real patterns.

![SHAP](results/shap_importance.png)

**Drift.** Comparing the inputs of the training period with those of the test year (Population Stability Index):

- The calendar features are stable (PSI close to 0), as they should be.
- The recent-level features shifted a lot (PSI around 5, where 0.25 already counts as a large shift), because flows
  were higher in the test year. **28% of the withdrawal forecasts had a 60-day level above anything seen in
  training.** Trees cannot extrapolate: beyond the training range they predict as if the value were the maximum seen.
- The error did not blow up, because SHAP ranks these two features only 10th and 13th to 14th out of 17: the forecast
  relies on the calendar, which did not drift. The error of each 20-day block moves between 11% and 26% with no
  clear upward trend over the year.

![drift](results/drift.png)

**The fix it suggests.** A *detrended* LightGBM learns the gap between the flow and its 20-day level instead of the
level itself, so it no longer needs to extrapolate. It improves withdrawals from 18.0% to 17.7% WAPE (about 2.5
standard deviations across seeds), where out-of-range inputs were common, and does not help deposits, where they were
rare (8%). A unit test checks the mechanism on synthetic flows that grow past the training range.

**MLflow.** Every backtest run (series × model × seed) is logged with its parameters and scores, and the final
LightGBM model of each series, trained on all the data, is registered in the model registry
(`cashflow-withdrawals-lightgbm`, `cashflow-deposits-lightgbm`). The tracking database stays local (`mlruns/`, not
committed); run the script to rebuild it.

## Method

1. **Data** ([`scripts/download.py`](scripts/download.py), [`src/cashflow/data.py`](src/cashflow/data.py)).
   Daily Treasury Statement, deposits and withdrawals table, from the Fiscal Data API. Only dates from
   18 April 2022 are used, when the table switched to one consistent layout (1,177 business days).
   - *Sub-Total* rows are dropped, otherwise lines are counted twice. After that, the line items add up to the
     published daily totals within $9 million (rounding).
   - **Operating flows** = total minus public debt cash issues (deposits) or redemptions (withdrawals). Debt
     auctions and maturities are scheduled, not forecast from the calendar.
2. **Features** ([`src/cashflow/features.py`](src/cashflow/features.py)): day of week, business day of the
   month, days to month end, tax days, Social Security payment days, first day after a holiday, the value at
   the same position one month and one year earlier (only if already known), and the recent level.
3. **Models** ([`src/cashflow/models.py`](src/cashflow/models.py)): seasonal naive, 20-day average,
   gradient boosting (`HistGradientBoostingRegressor`), and a small PyTorch MLP (64-32 units, Huber loss,
   AdamW). All models predict the log of the flow.
4. **Backtest** ([`src/cashflow/backtest.py`](src/cashflow/backtest.py)): rolling origin, refit every
   20 business days, forecasts for the next 20. Training rows only include target dates already observed.
5. **Anomalies** ([`src/cashflow/anomalies.py`](src/cashflow/anomalies.py)): robust z-score of
   log(actual / forecast).

## Tests and CI

`pytest` checks that the calendar flags are right on known dates, that changing future values does not change
any feature (no leakage), that each refit only sees past targets, that the model beats the baselines on
synthetic calendar-driven data, that subtotals and debt are handled correctly, that the drift index is near zero
for identical data and large for a shift, and that the detrended model follows flows that grow past the training
range. GitHub Actions runs lint,
tests and a small backtest on the committed data on every push.

## Run it

```bash
uv sync                                       # on macOS, LightGBM also needs: brew install libomp
uv run python scripts/download.py             # ~40 MB raw data, not committed
PYTHONPATH=src uv run python -m cashflow.data  # builds data/daily_flows.csv and data/top_lines.csv
PYTHONPATH=src uv run python scripts/run.py    # backtest, scores, anomalies, charts (~8 min on a laptop)
PYTHONPATH=src uv run python scripts/ml_extras.py   # LightGBM, SHAP, drift, MLflow (~4 min)
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse runs and registered models
uv run pytest
```

## Limits and next steps

- One public-sector account, not a company: no customer invoices or payment terms. The same method applies to
  a corporate treasury with its own calendar (payroll, supplier runs, VAT).
- Point forecasts only. Next: prediction intervals (quantile regression) so a treasurer can plan a cash buffer.
- One year of test data and three seeds. Results for a different period could differ.
- The features don't know which published days are federal holidays (like 3 July 2026). Adding a holiday flag
  is the obvious fix.

## Data and licence

Data: U.S. Department of the Treasury, Bureau of the Fiscal Service, Daily Treasury Statement
([fiscaldata.treasury.gov](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/)), a US
government work in the public domain. Amounts in the data are in millions of US dollars.
Code: MIT licence. Built with the help of AI tools.

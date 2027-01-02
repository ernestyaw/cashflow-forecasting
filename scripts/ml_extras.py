"""LightGBM vs scikit-learn, SHAP explanations, drift checks and MLflow tracking, on the same backtest.

  PYTHONPATH=src uv run python scripts/ml_extras.py      # ~3 min on a laptop
  uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse the runs

Every backtest run (series x model x seed) is logged in MLflow with its parameters and scores. The final LightGBM
model for each series is trained on all the data and registered in the MLflow model registry.
"""
import json
import time
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cashflow.backtest import backtest, scores
from cashflow.data import load_daily
from cashflow.drift import error_by_origin, feature_drift
from cashflow.features import FEATURES, HORIZON, make_rows
from cashflow.models import GradientBoosting, LightGBM, LightGBMDetrended

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = [0, 1, 2]
SERIES = {"withdrawals": "Withdrawals", "deposits": "Deposits"}
TEST_DAYS = 250
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e5e5e5", "#257de0", "#f47230"
LABELS = {"dow": "day of week", "dom": "day of month", "month": "month",
          "bd_of_month": "business day of month", "bd_to_month_end": "business days to month end",
          "first_bd": "first business day", "on_or_after_15": "on or after the 15th",
          "ss_3rd": "Social Security, 3rd", "ss_wednesday": "Social Security, Wednesday",
          "after_long_gap": "first day after a holiday", "quarterly_tax_day": "quarterly tax day",
          "april_tax_day": "April tax day", "same_pos_1m": "same day last month",
          "same_pos_12m": "same day last year", "level_20": "20-day level", "level_60": "60-day level",
          "h": "horizon (days ahead)"}


def rows_for(series: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Same rows as the backtest. train = targets known before the test period, test = forecasts made in it."""
    dates = series.index
    rows = make_rows(series, dates[60:-1], dates)
    rows["y"] = np.log(series.reindex(rows["target_date"]).to_numpy())
    start = dates[len(dates) - TEST_DAYS - 1]
    test_origins = dates[len(dates) - TEST_DAYS - 1:-1:HORIZON]
    return rows, rows[rows.target_date <= start], rows[rows.origin.isin(test_origins)]


def main() -> None:
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("cashflow-backtest")
    daily = load_daily()
    report = {}
    shap_tables, drift_tables, err_tables = {}, {}, {}
    for key in SERIES:
        s = daily[key]
        per_seed, fit_time = [], {}
        for seed in SEEDS:
            models = [GradientBoosting(seed), LightGBM(seed), LightGBMDetrended(seed)]
            t = time.time()
            res = backtest(s, test_days=TEST_DAYS, seed=seed, models=models)
            sc = scores(res)
            per_seed.append(sc.assign(seed=seed))
            fit_time[seed] = time.time() - t
            for m in models:
                with mlflow.start_run(run_name=f"{key}-{m.name}-seed{seed}"):
                    mlflow.log_params({"series": key, "model": m.name, "seed": seed,
                                       "test_days": TEST_DAYS, "horizon": HORIZON,
                                       **{k: v for k, v in m.m.get_params().items()
                                          if isinstance(v, (int, float, str)) and v is not None}})
                    mlflow.log_metrics({"wape": float(sc.loc[m.name, "WAPE"]),
                                        "mae_bn": float(sc.loc[m.name, "MAE ($bn)"])})
            if seed == 0:
                err_tables[key] = {m.name: error_by_origin(res, m.name) for m in models}
        s_all = pd.concat(per_seed).reset_index().groupby("model").agg(
            wape=("WAPE", "mean"), wape_sd=("WAPE", "std"), mae_bn=("MAE ($bn)", "mean"))

        rows, train, test = rows_for(s)
        # SHAP: explain the LightGBM model trained on the data known before the test period.
        lgbm = LightGBM(0).fit(train, train["y"].to_numpy())
        sv = shap.TreeExplainer(lgbm.m).shap_values(test[FEATURES])
        imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
        shap_tables[key] = imp
        # Drift: training inputs vs the inputs seen during the test year, plus the target itself.
        drift = feature_drift(train, test, FEATURES)
        target = feature_drift(train.assign(log_flow=train.y), test.assign(log_flow=test.y), ["log_flow"])
        drift_tables[key] = drift
        e = err_tables[key]["LightGBM"]
        half = len(e) // 2
        above = {f: round(float((test[f] > train[f].max()).mean()), 4) for f in ("level_20", "level_60")}
        report[key] = {
            "scores": s_all.round(4).reset_index().to_dict("records"),
            "shap_top": {LABELS[f]: round(float(v), 4) for f, v in imp.head(6).items()},
            "shap_rank_of_level_features": {f: int(list(imp.index).index(f)) + 1
                                            for f in ("level_20", "level_60")},
            "drift_top": drift.head(5).round(4).to_dict("records"),
            "target_psi": round(float(target.psi[0]), 4),
            "test_rows_above_training_max": above,
            "lightgbm_wape_first_half_of_test": round(float(e.wape[:half].mean()), 4),
            "lightgbm_wape_second_half_of_test": round(float(e.wape[half:].mean()), 4),
        }
        # Register the production candidate: LightGBM trained on everything known today.
        final = LightGBM(0).fit(rows.dropna(subset=["y"]), rows.dropna(subset=["y"])["y"].to_numpy())
        with mlflow.start_run(run_name=f"{key}-LightGBM-final"):
            mlflow.log_params({"series": key, "model": "LightGBM", "train_rows": int(rows.y.notna().sum())})
            mlflow.log_metric("backtest_wape", float(s_all.loc["LightGBM", "wape"]))
            mlflow.lightgbm.log_model(final.m, name="model", input_example=test[FEATURES].head(3),
                                      registered_model_name=f"cashflow-{key}-lightgbm")
    (OUT / "ml_extras.json").write_text(json.dumps(report, indent=2, default=str))
    plot_shap(shap_tables, OUT / "shap_importance.png")
    plot_drift(drift_tables, err_tables, OUT / "drift.png")
    print(json.dumps(report, indent=1, default=str))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def plot_shap(tables: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, (key, imp) in zip(axes, tables.items()):
        top = imp.head(8)[::-1]
        ax.barh([LABELS[f] for f in top.index], top.to_numpy(), color=BLUE, height=0.6)
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(SERIES[key], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Mean |SHAP value| (effect on log flow)", color=INK2, fontsize=9)
    fig.suptitle("What drives the LightGBM forecast (SHAP, test year)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_drift(drift: dict, err: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    d = drift["withdrawals"].head(8)[::-1]
    axes[0].barh([LABELS[f] for f in d.feature], d.psi, color=BLUE, height=0.6)
    axes[0].axvline(0.25, color=INK2, lw=1, ls="--")
    axes[0].text(0.255, -0.6, "large shift (0.25)", color=INK2, fontsize=8)
    style(axes[0])
    axes[0].grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_title("Input drift, withdrawals: training vs test year", color=INK, fontsize=10, loc="left")
    axes[0].set_xlabel("Population Stability Index", color=INK2, fontsize=9)
    for key, color in (("withdrawals", BLUE), ("deposits", ORANGE)):
        e = err[key]["LightGBM"]
        axes[1].plot(e.origin, e.wape * 100, color=color, lw=2, marker="o", ms=4, label=SERIES[key])
    style(axes[1])
    axes[1].grid(axis="y", color=GRID, linewidth=0.8)
    axes[1].set_title("LightGBM error of each 20-day forecast block", color=INK, fontsize=10, loc="left")
    axes[1].set_ylabel("WAPE, %", color=INK2, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

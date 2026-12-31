"""Run the full study: backtest both series, score models over seeds, flag anomalies, plot."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cashflow.anomalies import flag
from cashflow.backtest import backtest, scores
from cashflow.data import TOP_LINES, load_daily

OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = [0, 1, 2]
SERIES = {"withdrawals": "Withdrawals", "deposits": "Deposits"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = {"Gradient boosting": "#257de0", "PyTorch MLP": "#f47230",
          "20-day average": "#00b894", "Seasonal naive": "#f2a600"}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    daily = load_daily()
    lines = pd.read_csv(TOP_LINES, parse_dates=["date"])
    summary, flagged = {}, []
    for key, label in SERIES.items():
        runs = []
        for seed in SEEDS:
            res = backtest(daily[key], seed=seed)
            runs.append(scores(res).assign(seed=seed))
            if seed == 0:
                res.to_csv(OUT / f"backtest_{key}.csv", index=False)
                first = res
        s = pd.concat(runs).reset_index().groupby("model").agg(
            mae_bn=("MAE ($bn)", "mean"), mae_sd=("MAE ($bn)", "std"),
            wape=("WAPE", "mean"), wape_sd=("WAPE", "std"), days=("n", "first"))
        summary[key] = s.sort_values("wape").round(4).reset_index().to_dict("records")
        an = flag(first)
        direction = "Deposits" if key == "deposits" else "Withdrawals"
        for _, r in an.iterrows():
            day = lines[(lines.date == r.target_date) & (lines.direction == direction)]
            top = day.iloc[0] if len(day) else None
            flagged.append({"series": key, "date": r.target_date.date().isoformat(),
                            "actual_bn": round(r.actual / 1000, 1),
                            "forecast_bn": round(r.forecast / 1000, 1),
                            "z": round(float(r.z), 1),
                            "largest_line": None if top is None else top.line_item,
                            "largest_line_bn": None if top is None else round(top.amount / 1000, 1)})
        plot_forecast(first, label, OUT / f"forecast_{key}.png")
    test = pd.read_csv(OUT / "backtest_withdrawals.csv", parse_dates=["target_date"])
    info = {"data": "US Treasury Daily Treasury Statement, operating flows (no public debt)",
            "first_day": str(daily.index.min().date()), "last_day": str(daily.index.max().date()),
            "business_days": len(daily), "test_from": str(test.target_date.min().date()),
            "horizon_business_days": 20, "seeds": SEEDS}
    (OUT / "metrics.json").write_text(json.dumps({"setup": info, "scores": summary}, indent=2))
    pd.DataFrame(flagged).to_csv(OUT / "anomalies.csv", index=False)
    plot_scores(summary, OUT / "wape_by_model.png")
    print(json.dumps(summary, indent=1))
    print(pd.DataFrame(flagged).to_string())


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_forecast(res: pd.DataFrame, label: str, path: Path) -> None:
    """Last 120 test days: actual vs gradient boosting, 1-20 days ahead (shortest horizon)."""
    r = res[res.model == "Gradient boosting"].sort_values("target_date").tail(120)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.plot(r.target_date, r.actual / 1000, color=INK2, lw=1.6, label="Actual")
    ax.plot(r.target_date, r.forecast / 1000, color=COLORS["Gradient boosting"], lw=2,
            label="Forecast, made 1 to 20 business days ahead")
    style(ax)
    ax.set_ylabel("$ billions per day", color=INK2, fontsize=9)
    ax.set_title(f"US Treasury daily {label.lower()}, excluding public debt: "
                 "forecast vs actual", color=INK, fontsize=11, loc="left", pad=26)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=2, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scores(summary: dict, path: Path) -> None:
    models = [m["model"] for m in summary["withdrawals"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150, sharex=True)
    for ax, (key, label) in zip(axes, SERIES.items()):
        rows = {m["model"]: m for m in summary[key]}
        y = np.arange(len(models))[::-1]
        w = [rows[m]["wape"] * 100 for m in models]
        sd = [(rows[m]["wape_sd"] or 0) * 100 for m in models]
        ax.barh(y, w, xerr=sd, height=0.55, color=[COLORS[m] for m in models],
                error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
        for yi, v, e in zip(y, w, sd):
            ax.text(v + e + 1.5, yi, f"{v:.0f}%", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, models)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(label, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("WAPE, % of actual flow (lower is better)", color=INK2, fontsize=9)
    fig.suptitle("Forecast error, 20 business days ahead, last 250 business days",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

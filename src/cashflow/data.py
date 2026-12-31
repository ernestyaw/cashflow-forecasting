"""Turn the raw Daily Treasury Statement rows into one row per business day.

Amounts are in millions of US dollars. "Operating" flows leave out public debt cash
issues and redemptions: those are scheduled auctions and maturities, not flows a
treasurer forecasts from the calendar.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "deposits_withdrawals.csv"
DAILY = ROOT / "data" / "daily_flows.csv"
TOP_LINES = ROOT / "data" / "top_lines.csv"


def build_daily(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["amt"] = pd.to_numeric(raw["transaction_today_amt"], errors="coerce").fillna(0.0)
    raw["record_date"] = pd.to_datetime(raw["record_date"])
    total = raw["account_type"].str.contains("Total", na=False)
    debt = raw["transaction_catg"].astype(str).str.startswith("Public Debt Cash")
    # "Sub-Total" lines repeat the sum of the lines above them: drop them.
    raw = raw[~raw["transaction_catg"].astype(str).str.contains("Sub-Total|Subtotal", case=False)]
    total, debt = total[raw.index], debt[raw.index]

    def per_day(mask: pd.Series, kind: str) -> pd.Series:
        sel = raw[mask & (raw["transaction_type"] == kind)]
        return sel.groupby("record_date")["amt"].sum()

    out = pd.DataFrame({
        "total_deposits": per_day(total, "Deposits"),
        "total_withdrawals": per_day(total, "Withdrawals"),
        "debt_issues": per_day(~total & debt, "Deposits"),
        "debt_redemptions": per_day(~total & debt, "Withdrawals"),
        "detail_deposits": per_day(~total, "Deposits"),
        "detail_withdrawals": per_day(~total, "Withdrawals"),
    }).fillna(0.0)
    out["deposits"] = out["total_deposits"] - out["debt_issues"]
    out["withdrawals"] = out["total_withdrawals"] - out["debt_redemptions"]
    out.index.name = "date"
    return out


def top_lines(raw: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The n largest operating line items per day and direction (used to explain anomalies)."""
    r = raw[~raw["account_type"].str.contains("Total", na=False)].copy()
    c = r["transaction_catg"].astype(str)
    r = r[~c.str.contains("Sub-Total|Subtotal", case=False) & ~c.str.startswith("Public Debt Cash")]
    r["amt"] = pd.to_numeric(r["transaction_today_amt"], errors="coerce").fillna(0.0)
    r = r.sort_values("amt", ascending=False).groupby(["record_date", "transaction_type"]).head(n)
    return (r.rename(columns={"record_date": "date", "transaction_type": "direction",
                              "transaction_catg": "line_item", "amt": "amount"})
             [["date", "direction", "line_item", "amount"]].sort_values(["date", "direction"]))


def load_daily() -> pd.DataFrame:
    return pd.read_csv(DAILY, parse_dates=["date"], index_col="date")


if __name__ == "__main__":
    raw = pd.read_csv(RAW)
    d = build_daily(raw)
    top_lines(raw).to_csv(TOP_LINES, index=False)
    gap_dep = (d["total_deposits"] - d["detail_deposits"]).abs().max()
    gap_wd = (d["total_withdrawals"] - d["detail_withdrawals"]).abs().max()
    print(f"{len(d)} days {d.index.min().date()} -> {d.index.max().date()}")
    print(f"max |total - sum of lines|: deposits {gap_dep:.0f}, withdrawals {gap_wd:.0f} ($M)")
    d[["deposits", "withdrawals", "debt_issues", "debt_redemptions"]].round(0).to_csv(DAILY)
    print(d[["deposits", "withdrawals"]].describe().round(0).to_string())

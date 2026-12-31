"""Download the US Treasury Daily Treasury Statement, deposits and withdrawals table.

Source: U.S. Department of the Treasury, Fiscal Data (public domain).
https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/
Only dates from 2022-04-18 are used: from then on the table has one consistent layout
with a total row per day.
"""
from pathlib import Path

import pandas as pd
import requests

URL = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/"
       "accounting/dts/deposits_withdrawals_operating_cash")
START = "2022-04-18"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "deposits_withdrawals.csv"
FIELDS = "record_date,account_type,transaction_type,transaction_catg,transaction_today_amt"


def main() -> None:
    rows, page = [], 1
    while True:
        r = requests.get(URL, params={"filter": f"record_date:gte:{START}", "fields": FIELDS,
                                      "page[size]": 10000, "page[number]": page,
                                      "sort": "record_date"}, timeout=120)
        r.raise_for_status()
        d = r.json()
        rows += d["data"]
        if page >= d["meta"]["total-pages"]:
            break
        page += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()

# Step 5 of the data build: DAILY quotes for exactly the contracts vol_test.py used, for the daily risk report.
# Run AFTER vol_test.py (it saves data/legs.parquet and data/R.parquet):  python data_prep/5_pull_daily_quotes.py
# Needs a WRDS account with OptionMetrics: set the environment variable WRDS_USERNAME.
# Entries: the 60 validation entries (2016-2020) plus the arm-2 entries before 2016 (12): every day's quote for the
# six legs of each window (straddle call and put; condor short put, short call, long put, long call), entry to expiry.
# Output: data/daily/opt_daily_YYYYMMDD.parquet, one per entry: optionid, date, best_bid, best_offer,
#         impl_volatility, delta. Finished entries are skipped. About 15 minutes.
import argparse
import os
import time
from pathlib import Path
import pandas as pd
import wrds

DATA = Path("data")
OUT = DATA / "daily"
LAST_DAY = pd.Timestamp("2021-01-31")
LEG_COLS = ["optionid_c", "optionid_p", "optionid_sp", "optionid_sc", "optionid_lp", "optionid_lc"]
db = None


def q(sql):
    global db
    for attempt in range(5):
        try:
            if db is None:
                db = wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME"))
            return db.raw_sql(sql)
        except Exception as e:
            print("retry", attempt + 1, str(e)[:120], flush=True)
            try:
                db.close()
            except Exception:
                pass
            db = None
            time.sleep(20)
    raise RuntimeError("WRDS gave up")


def arr(xs):
    return "ARRAY[" + ",".join(str(int(x)) for x in xs) + "]"


ap = argparse.ArgumentParser()
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
legs = pd.read_parquet(DATA / "legs.parquet")
R = pd.read_parquet(DATA / "R.parquet", columns=["date", "buy2", "sell2"])
valid = set(legs.loc[legs["date"] > "2016-01-01", "date"].unique())
arm2 = set(R.loc[R["buy2"] | R["sell2"], "date"].unique())
entries = sorted(valid | arm2)
print(f"{len(entries)} entries ({len(valid)} validation + {len(arm2 - valid)} arm-2 before 2016)", flush=True)
if a.test:
    entries = entries[-1:]
for d in entries:
    d = pd.Timestamp(d)
    f = OUT / f"opt_daily_{d:%Y%m%d}.parquet"
    if f.exists() and not a.test:
        continue
    w = legs[legs["date"] == d]
    ids = pd.unique(pd.concat([w[c] for c in LEG_COLS]).dropna().astype("int64"))
    secs = pd.unique(w["secid"].dropna().astype("int64"))
    end = min(d + pd.Timedelta(days=40), LAST_DAY)
    parts = []
    for y in range(d.year, end.year + 1):
        parts.append(q(f"""
            select optionid, date, best_bid, best_offer, impl_volatility, delta
            from optionm.opprcd{y}
            where secid = any({arr(secs)})
              and date between '{d:%Y-%m-%d}' and '{end:%Y-%m-%d}'
              and optionid = any({arr(ids)})"""))
    x = pd.concat(parts, ignore_index=True)
    x["date"] = pd.to_datetime(x["date"])
    x["optionid"] = x["optionid"].astype("int64")
    for c in ["best_bid", "best_offer", "impl_volatility", "delta"]:
        x[c] = x[c].astype("float64")
    print(f"{d:%Y-%m-%d}: {len(ids):,} contracts, found {x['optionid'].nunique():,}, {len(x):,} rows", flush=True)
    if a.test:
        break
    x.to_parquet(f, index=False)

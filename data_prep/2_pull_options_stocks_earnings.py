# Step 2 of the data build: option chains at every entry day, CRSP daily stock data, earnings report dates.
# Run from the repo folder:  python data_prep/2_pull_options_stocks_earnings.py        (--test: one entry day)
# Needs a WRDS account with OptionMetrics, CRSP and Compustat: set the environment variable WRDS_USERNAME.
# Input:  data/model_panel.parquet (step 1): the stock universe, one set of permnos per month end.
# Output, in data/:
#   chain_YYYYMM.parquet       one per entry day. Entry day = the first trading day after each monthly expiry
#                              (third Friday). Stocks = the PREVIOUS month-end's universe (known at entry). Contracts =
#                              each stock's next standard monthly expiry at least 20 calendar days out (24-35 days),
#                              every strike with 0.02 <= |delta| <= 0.98: bid, ask, IV, delta, vega, open interest,
#                              volume, optionid, forward price, plus the stock's close on the entry day.
#   link_secid_permno.parquet  OptionMetrics secid -> CRSP permno (WRDS link table, score 1)
#   stock_daily_YYYY.parquet   CRSP daily for those permnos, 2002 to 2021-01-31: return, price, closing bid/ask,
#                              cumulative price factor, volume
#   earnings_dates.parquet     Compustat quarterly report dates (rdq), linked to permno through CCM
# Entries 2003-01 to 2020-12 only: 2021-2025 is the sealed holdout and is not pulled here.
# A full run takes a few hours; finished files are skipped, so it can be restarted.
import argparse
import os
import time
from pathlib import Path
import pandas as pd
import wrds

DATA = Path("data")
LAST_STOCK_DAY = pd.Timestamp("2021-01-31")   # covers the last entry's expiry (2021-01-15)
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


def universe():
    u = pd.read_parquet(DATA / "model_panel.parquet", columns=["eom", "permno"]).drop_duplicates()
    u["ym"] = u["eom"].dt.to_period("M")
    return {ym: set(g["permno"].astype(int)) for ym, g in u.groupby("ym")}


def entry_days():
    # trading days = the S&P 500 index rows in OptionMetrics secprd (secid 108105); works for both expiry
    # conventions (Saturday expiry before 2015-02)
    td = []
    for y in range(2003, 2021):
        td += list(pd.to_datetime(q(f"select date from optionm.secprd{y} where secid = 108105")["date"]))
    td = pd.DatetimeIndex(sorted(td))
    out = []
    for m in pd.period_range("2003-01", "2020-12", freq="M"):
        first = m.to_timestamp()
        third_friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7) + pd.Timedelta(weeks=2)
        nxt = td[td > third_friday]
        if len(nxt):
            out.append(nxt[0])
    return out


def pull_chains(test=False):
    U = universe()
    link = q("select secid, sdate, edate, permno from wrdsapps.opcrsphist where score = 1")
    for c in ("sdate", "edate"):
        link[c] = pd.to_datetime(link[c])
    link.to_parquet(DATA / "link_secid_permno.parquet")
    days = entry_days()
    if test:
        days = [d for d in days if d.strftime("%Y-%m") == "2015-06"]
    keys = sorted(U)
    for t in days:
        f = DATA / f"chain_{t:%Y%m}.parquet"
        if f.exists() and not test:
            continue
        prior = [k for k in keys if k < t.to_period("M")]       # the previous month-end's universe
        perms = U[prior[-1]] if prior else set()
        L = link[(link["sdate"] <= t) & (link["edate"] >= t) & link["permno"].isin(perms)]
        if L.empty:
            print("no universe for", t.date(), flush=True)
            continue
        sec = arr(L["secid"].unique())
        y, d = t.year, f"{t:%Y-%m-%d}"
        ch = q(f"""
            with c as (select secid, min(exdate) as ex from optionm.opprcd{y}
                       where date = '{d}' and expiry_indicator is null and exdate >= date '{d}' + 20
                         and secid = any({sec}) group by secid)
            select o.secid, o.date, o.exdate, o.cp_flag, o.strike_price / 1000.0 as strike, o.best_bid, o.best_offer,
                   o.volume, o.open_interest, o.impl_volatility, o.delta, o.vega, o.optionid, o.cfadj,
                   o.am_settlement, o.contract_size, o.ss_flag, o.forward_price
            from optionm.opprcd{y} o join c on o.secid = c.secid and o.exdate = c.ex
            where o.date = '{d}' and o.expiry_indicator is null and abs(o.delta) between 0.02 and 0.98""")
        px = q(f"select secid, close as spot, cfadj as spot_cfadj from optionm.secprd{y} "
               f"where date = '{d}' and secid = any({sec})")
        ch = ch.merge(px, on="secid", how="left").merge(L[["secid", "permno"]].drop_duplicates("secid"),
                                                       on="secid", how="left")
        for c in ("date", "exdate"):
            ch[c] = pd.to_datetime(ch[c])
        print(f"chain {t.date()}: {len(ch):,} rows, {ch['secid'].nunique():,} stocks of {len(perms):,}", flush=True)
        if test:
            return ch
        ch.to_parquet(f, index=False)


def pull_stock_daily():
    perms = sorted(set().union(*universe().values()))
    pa = arr(perms)
    for y in range(2002, 2022):
        f = DATA / f"stock_daily_{y}.parquet"
        if f.exists():
            continue
        d = q(f"""select permno, dlycaldt as date, dlyret as ret, dlyprc as prc, dlybid as bid, dlyask as ask,
                         dlycumfacpr as cumfacpr, dlyvol as vol
                  from crsp.dsf_v2 where dlycaldt between '{y}-01-01' and '{y}-12-31' and permno = any({pa})""")
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["date"] <= LAST_STOCK_DAY]
        d.to_parquet(f, index=False)
        print(f"stock daily {y}: {len(d):,} rows, {d['permno'].nunique():,} permnos", flush=True)


def pull_earnings():
    f = DATA / "earnings_dates.parquet"
    if f.exists():
        return
    e = q("""select f.gvkey, f.datadate, f.rdq, l.lpermno as permno
             from comp.fundq f join crsp.ccmxpf_lnkhist l on f.gvkey = l.gvkey
             where f.rdq between '2002-01-01' and '2026-06-30'
               and l.linktype in ('LU', 'LC') and l.linkprim in ('P', 'C')
               and f.rdq >= l.linkdt and (l.linkenddt is null or f.rdq <= l.linkenddt)
               and f.indfmt = 'INDL' and f.datafmt = 'STD' and f.consol = 'C' and f.popsrc = 'D'""")
    e["rdq"] = pd.to_datetime(e["rdq"])
    e = e.dropna(subset=["permno"]).drop_duplicates(["permno", "rdq"])
    # a report DATE is announced in advance, so later dates are allowed (days to the next report)
    e.to_parquet(f, index=False)
    print(f"earnings dates: {len(e):,} rows, {e['permno'].nunique():,} permnos", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if a.test:
        pull_chains(test=True)
    else:
        pull_earnings()
        pull_stock_daily()
        pull_chains()
        print("done", flush=True)

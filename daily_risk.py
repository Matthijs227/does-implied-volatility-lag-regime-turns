# The daily risk report: every window marked to market every day, so worst day and expected shortfall 1% can be
# measured (pre-registration: "risk report ... with daily P&L: expected shortfall 1% and 5%, worst day").
# Run after vol_test.py and data_prep/5_pull_daily_quotes.py.
#
# The rule, per window and stock day (entry = day 0, t_last = the expiry day):
#   options   each leg at its MID = (bid + ask) / 2; straddle V = call + put; condor V = -sp + lp - sc + lc
#             on t_last V = the payoff from vol_test.py (not the mid)
#             day 0: V - premium paid (straddle), V + credit received (condor) = the cost of crossing the bid/ask
#             day t: V today - V yesterday
#   hedge     + the previous day's hedge P&L (earned over day t) - today's hedge cost
#   so each window's days add up to its vol_test.py P&L exactly.
# daily return = daily P&L / premium (straddle) or / max loss (condor), the same capital as vol_test.py.
# One number per stock day and leg = the sum of that day's window returns / the number of windows the entry has
# in that leg (so the days of one entry add up to that entry's monthly number).

import numpy as np
import pandas as pd
from risk_tools import risk_report

R = pd.read_parquet("data/R.parquet")
P = pd.read_parquet("data/paths.parquet")
legs = pd.read_parquet("data/legs.parquet")
Q = pd.read_parquet("data/daily/")
Q["mid"] = (Q["best_bid"] + Q["best_offer"]) / 2
print("daily quotes:", len(Q), "| best bid 0:", int((Q["best_bid"] == 0).sum()))

# the windows with daily quotes: validation entries and the arm-2 entries, main windows only
W = R[(~R["earn_in"]) & ((R["date"] > "2016-01-01") | R["buy2"] | R["sell2"])]
W = W.merge(legs[["date", "permno", "optionid_sp", "optionid_sc", "optionid_lp", "optionid_lc"]], on=["date", "permno"], how="left")
print("windows:", len(W), "on", W["date"].nunique(), "entries")
X = P.merge(W[["date", "permno", "optionid_p", "optionid_c", "optionid_sc", "optionid_sp", "optionid_lp", "optionid_lc", "premium", "credit", "max_loss", "payoff", "payoff_condor", "pnl", "pnl_condor", "signal", "buy2", "sell2"]].rename(columns={"date": "entry"}), on=["entry", "permno"])
X = X.sort_values(["entry", "permno", "date"])
for leg in ["c", "p", "sp", "sc", "lp", "lc"]:
    X = X.merge(Q[["optionid", "date", "mid"]].rename(columns={"optionid": "optionid_" + leg, "mid": "m_" + leg}), on=["optionid_" + leg, "date"], how="left")
print("window days:", len(X))
# a day with no quote for a contract: carry that window's last mid forward
for leg in ["c", "p", "sp", "sc", "lp", "lc"]:
    print("  missing mids before carrying forward,", leg, int((X["m_" + leg].isna() & X["optionid_" + leg].notna()).sum()))
    X["m_" + leg] = X.groupby(["entry", "permno"])["m_" + leg].ffill()

X["first"] = X.groupby(["entry", "permno"])["date"].transform("min") == X["date"]
X["last"] = X.groupby(["entry", "permno"])["date"].transform("max") == X["date"]
X["V_st"] = (X["m_c"] + X["m_p"]).where(~X["last"], X["payoff"])
X["V_co"] = (-X["m_sp"] + X["m_lp"] - X["m_sc"] + X["m_lc"]).where(~X["last"], X["payoff_condor"])
X["dV_st"] = (X["V_st"] - X.groupby(["entry", "permno"])["V_st"].shift(1)).where(~X["first"], (X["V_st"] - X["premium"]))
X["dV_co"] = (X["V_co"] - X.groupby(["entry", "permno"])["V_co"].shift(1)).where(~X["first"], (X["V_co"] + X["credit"]))
X["pnl_st_day"] = X["dV_st"] + (X.groupby(["entry", "permno"])["hedge_pnl"].shift(1).fillna(0)) - X["hedge_costs"]
X["pnl_co_day"] = X["dV_co"] + (X.groupby(["entry", "permno"])["hedge_pnl_condor"].shift(1).fillna(0)) - X["hedge_costs_condor"]

# check: each window's days add up to its P&L
g = X.groupby(["entry", "permno"])
chk = g[["pnl_st_day", "pnl_co_day"]].sum().join(g[["pnl", "pnl_condor"]].first())
print("check, max |sum of days - window P&L|: straddle", (chk["pnl_st_day"] - chk["pnl"]).abs().max(),
      "| condor", (chk["pnl_co_day"] - chk["pnl_condor"]).abs().max())

X["r_st_day"] = X["pnl_st_day"] / X["premium"]
X["r_co_day"] = X["pnl_co_day"] / X["max_loss"]

def daily(rows, col):
    rows = rows[rows[col].notna()]
    n = rows.groupby("entry")["permno"].transform("nunique")
    return (rows[col] / n).groupby(rows["date"]).sum()

V = X[X["entry"] > "2016-01-01"]
always_buy = daily(V, "r_st_day")
always_sell = daily(V, "r_co_day")
sig_buy = daily(V[V["signal"] < 0], "r_st_day")
sig_sell = daily(V[V["signal"] > 0], "r_co_day")
arm2_buy = daily(X[X["buy2"]], "r_st_day")
arm2_sell = daily(X[X["sell2"]], "r_co_day")
print()
for name, s in [("always_buy", always_buy), ("always_sell", always_sell), ("sig_buy", sig_buy), ("sig_sell", sig_sell), ("arm2 buy", arm2_buy), ("arm2 sell", arm2_sell)]:
    print(f"{name:12s} days {len(s):5d}  mean {s.mean():.5f}")
print()
risk_report("always_sell", always_sell, per_year=252)
risk_report("always_buy", always_buy, per_year=252)
risk_report("sig_sell", sig_sell, per_year=252)
risk_report("sig_buy", sig_buy, per_year=252)
risk_report("arm2 buy", arm2_buy, per_year=252)
risk_report("arm2 sell", arm2_sell, per_year=252)

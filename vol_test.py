# Does implied volatility lag the regime turns? US single-stock options, 2003-2020, real bid/ask.
#
# Hypothesis (written before any data): implied volatility is anchored on RECENT volatility, so it lags the turn
#   into stress  -> implied BELOW the realized vol that follows -> BUY vol  (delta-hedged straddle)
#   back to calm -> implied ABOVE the realized vol that follows -> SELL vol (delta-hedged iron condor)
#
# Pre-registration (2026-11-25; full table and dated choices in the README):
#   signal   log implied vol minus an XGBoost forecast of log realized vol over the option's life
#            (< 0 buy vol, > 0 sell vol). Train < 2013, early stopping 2013-2015, validation 2016-2020
#   legs     ATM straddle bought at the ask; iron condor (short ~0.275 delta, long ~0.10 delta) at bid/ask;
#            both delta-hedged daily at the close, stock half-spread charged, held to expiry
#   bench    always-buy and always-sell on the same stocks and dates
#   pass     t >= 2 at bid/ask AND paired beat of the benchmark AND holds without the best year
#   arm 2    the regime model's stress/calm switch, all entries 2003-2020
#   other    earnings windows separate; risk report; 2021-2025 sealed (not in data/)
#
# Data: built by the scripts in data_prep/ (see README). This script saves data/legs.parquet (the contracts used,
# for the daily quote pull), data/R.parquet (one row per window) and data/paths.parquet (one row per window per day).

import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from risk_tools import risk_report

# ---------------------------------------------------------------
# Step 1: the entry table, one ATM straddle per stock per entry day
# ---------------------------------------------------------------
files = sorted(Path("data").glob("chain_*.parquet"))
cols = ["secid", "permno", "date", "exdate", "cp_flag", "strike", "best_bid", "best_offer", "impl_volatility", "delta", "optionid", "spot"]
chains = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
nums = ["strike", "best_bid", "best_offer", "impl_volatility", "delta", "spot"]
for c in nums:
    chains[c] = chains[c].astype("float64")
print("chain rows:", len(chains), "| entry days:", chains["date"].nunique())

# the next monthly expiry = the most common exdate on each entry day
def most_common(s): return s.mode()[0]
next_exp = chains.groupby("date")["exdate"].agg(most_common)
ex_date = chains["date"].map(next_exp)
chains = chains[chains["exdate"] == ex_date]
days_to_expiry = (next_exp - next_exp.index).dt.days
print("days to expiry:", days_to_expiry.value_counts().sort_index().to_dict())

# stock-entries with duplicated series (same strike and type twice) are dropped whole
dup = chains.duplicated(["date", "secid", "strike", "cp_flag"], keep=False)
bad_entries = chains[dup][["date", "secid"]].drop_duplicates()
print("duplicated series rows:", int(dup.sum()), "| stock-entries dropped:", len(bad_entries))
chains["dup"] = dup
chains["bad"] = chains.groupby(["date", "secid"])["dup"].transform("any")
chains = chains[chains["bad"] == False]
print("rows after the duplicate drop:", len(chains))

# real quotes only; strikes with both a call and a put; the strike nearest the spot (the lower one on a tie)
chains = chains[(chains["best_bid"] > 0) & (chains["best_offer"] > chains["best_bid"])]
print("rows with a real quote:", len(chains))
chains["n_types"] = chains.groupby(["date", "secid", "strike"])["cp_flag"].transform("nunique")
chains = chains[chains["n_types"] == 2]
chains["dist"] = (chains["strike"] - chains["spot"]).abs()
chains["min_dist"] = chains.groupby(["date", "secid"])["dist"].transform("min")
chains = chains[chains["dist"] == chains["min_dist"]]
chains["min_strike"] = chains.groupby(["date", "secid"])["strike"].transform("min")
chains = chains[chains["strike"] == chains["min_strike"]]

calls = chains[chains["cp_flag"] == "C"]
puts = chains[chains["cp_flag"] == "P"]
straddle = calls.merge(puts[["date", "secid", "best_bid", "best_offer", "impl_volatility", "optionid"]], on=["date", "secid"], suffixes=("_c", "_p"))
straddle["mid"] = (straddle["best_bid_c"] + straddle["best_offer_c"] + straddle["best_offer_p"] + straddle["best_bid_p"]) / 2
straddle["spread"] = (straddle["best_offer_c"] - straddle["best_bid_c"] + straddle["best_offer_p"] - straddle["best_bid_p"]) / straddle["mid"]
straddle["iv_atm"] = (straddle["impl_volatility_c"] + straddle["impl_volatility_p"]) / 2
# universe: straddle bid/ask at most 10% of its mid (rounded: exact 10% ties stay in)
liquid = straddle[straddle["spread"].round(10) <= 0.10].copy()
liquid_per_day = liquid.groupby("date").size()
print("ATM straddles:", len(straddle), "| liquid:", len(liquid), "| per entry day: mean", round(liquid_per_day.mean(), 1),
      "min", liquid_per_day.min(), "on", liquid_per_day.idxmin().date())

# ---------------------------------------------------------------
# Step 2: the stock days, split / delisting filters, the earnings flag
# ---------------------------------------------------------------
stock_files = sorted(Path("data").glob("stock_daily_*.parquet"))
stock_cols = ["permno", "date", "ret", "prc", "bid", "ask", "cumfacpr"]
stock = pd.concat([pd.read_parquet(f, columns=stock_cols) for f in stock_files], ignore_index=True)
stock = stock[stock["permno"].isin(liquid["permno"])]
stock_nums = ["ret", "prc", "bid", "ask", "cumfacpr"]
for c in stock_nums:
    stock[c] = stock[c].astype("float64")
stock = stock.sort_values(["permno", "date"])
days = pd.DatetimeIndex(sorted(stock["date"].unique()))

# t_last = the last trading day on or before expiry
pos = days.searchsorted(liquid["exdate"], side="right") - 1
liquid["t_last"] = days[pos]
look = stock[["permno", "date", "prc", "cumfacpr"]]
look0 = look.rename(columns={"prc": "prc0", "cumfacpr": "cumfacpr0"})
lookT = look.rename(columns={"prc": "prcT", "cumfacpr": "cumfacprT", "date": "t_last"})
liquid = liquid.merge(look0, on=["permno", "date"], how="left")
liquid = liquid.merge(lookT, on=["permno", "t_last"], how="left")
print("windows:", len(liquid), "| no stock price at entry:", int(liquid["prc0"].isna().sum()),
      "| no stock row on t_last (delisted before expiry, dropped):", int(liquid["prcT"].isna().sum()))
liquid = liquid[liquid["prcT"].notna()]
liquid = liquid[liquid["cumfacpr0"] == liquid["cumfacprT"]]   # a split inside the window: dropped

earn = pd.read_parquet("data/earnings_dates.parquet", columns=["permno", "rdq"])
earn["permno"] = earn["permno"].astype("Int64")
liquid["win_id"] = range(len(liquid))
pairs = liquid[["win_id", "permno", "date", "t_last"]].merge(earn, on=["permno"])
hits = pairs[(pairs["rdq"] > pairs["date"]) & (pairs["rdq"] <= pairs["t_last"])]
liquid["earn_in"] = liquid["win_id"].isin(hits["win_id"])
main = liquid[~liquid["earn_in"]].copy()
print("windows after the filters:", len(liquid), "| with earnings inside:", int(liquid["earn_in"].sum()),
      "| main:", len(main), "| main per entry day:", round(main.groupby("date").size().mean(), 1))

# ---------------------------------------------------------------
# Step 3: the features (known at entry) and the target (what came after)
# ---------------------------------------------------------------
stock["r"] = np.log(1 + stock["ret"])
stock["r2"] = stock["r"] ** 2
# past realized vol, annualized, in logs; zero-variance windows give -inf (checked below: none on main)
stock["rv_1w"] = np.log(np.sqrt(252 * stock.groupby("permno")["r2"].rolling(5, min_periods=5).mean().reset_index(level=0, drop=True)))
stock["rv_1m"] = np.log(np.sqrt(252 * stock.groupby("permno")["r2"].rolling(21, min_periods=21).mean().reset_index(level=0, drop=True)))
stock["rv_3m"] = np.log(np.sqrt(252 * stock.groupby("permno")["r2"].rolling(63, min_periods=63).mean().reset_index(level=0, drop=True)))
stock["rv_1y"] = np.log(np.sqrt(252 * stock.groupby("permno")["r2"].rolling(252, min_periods=252).mean().reset_index(level=0, drop=True)))
# jumps: days beyond 3 sd in the past year
stock["sd_1y"] = stock.groupby("permno")["r"].rolling(252, min_periods=252).std().reset_index(level=0, drop=True)
stock["jump"] = stock["r"].abs() > (3 * stock["sd_1y"])
stock["jump"] = stock["jump"].astype("float64")
stock["jumps_1y"] = stock.groupby("permno")["jump"].rolling(252, min_periods=252).sum().reset_index(level=0, drop=True)
# target: realized vol from entry to t_last, from running sums (entry day's own return excluded)
stock["r2_0"] = stock["r2"].fillna(0)
stock["cum_r2"] = stock.groupby("permno")["r2_0"].cumsum()
stock["has_r"] = stock["r2"].notna()
stock["has_r"] = stock["has_r"].astype("float64")
stock["cum_n"] = stock.groupby("permno")["has_r"].cumsum()

feat0 = stock[["permno", "date", "rv_1w", "rv_1m", "rv_3m", "rv_1y", "jumps_1y", "cum_r2", "cum_n"]].rename(columns={"cum_r2": "cum_r2_0", "cum_n": "cum_n_0"})
main = main.merge(feat0, on=["permno", "date"], how="left")
featT = stock[["permno", "date", "cum_r2", "cum_n"]].rename(columns={"date": "t_last", "cum_r2": "cum_r2_T", "cum_n": "cum_n_T"})
main = main.merge(featT, on=["permno", "t_last"], how="left")
main["n_days"] = main["cum_n_T"] - main["cum_n_0"]
main["target"] = np.log(np.sqrt(252 * (main["cum_r2_T"] - main["cum_r2_0"]) / main["n_days"]))
main["log_iv"] = np.log(main["iv_atm"])
main = main.sort_values(["date"])
earn = earn.sort_values(["rdq"])
main = pd.merge_asof(main, earn, left_on="date", right_on="rdq", by="permno", direction="forward", allow_exact_matches=False)
main["days_to_earn"] = (main["rdq"] - main["date"]).dt.days

ps = pd.read_parquet("data/p_stress.parquet")
main["me_prev"] = main["date"] - pd.offsets.MonthEnd(1)       # the month end before entry: known at entry
main["p_stress"] = main["me_prev"].map(ps["p_stress"])

print("main windows:", len(main), "| missing target or p_stress:", main[["cum_n_0", "cum_n_T", "target", "p_stress"]].isna().sum().to_dict())
print("share missing:", main[["rv_1w", "rv_1m", "rv_3m", "rv_1y", "jumps_1y", "days_to_earn"]].isna().mean().round(3).to_dict())
print("-inf in past vol:", np.isneginf(main[["rv_1w", "rv_1m", "rv_3m", "rv_1y"]]).sum().to_dict())
print("medians:", main[["rv_1m", "target", "log_iv", "days_to_earn"]].median().round(3).to_dict())

# ---------------------------------------------------------------
# Step 4: the forecasts and the signal
# ---------------------------------------------------------------
features = ["rv_1w", "rv_1m", "rv_3m", "rv_1y", "log_iv", "jumps_1y", "days_to_earn", "p_stress"]
train = main[main["date"] < "2013-01-01"]
stop = main[main["date"].between("2013-01-01", "2015-12-31")]
valid = main[main["date"] > "2016-01-01"].copy()

# F0: linear on log implied vol alone = implied minus its average premium (the one to beat)
mean_log_IV_train = train[["log_iv"]].mean()
f0 = LinearRegression()
f0.fit(train[["log_iv"]].fillna(mean_log_IV_train), train["target"])
valid["f0"] = f0.predict(valid[["log_iv"]].fillna(mean_log_IV_train))
print("\nF0 slope on log_iv:", f0.coef_.round(4)[0], "intercept:", f0.intercept_.round(4))

# F1: linear on past realized vol and implied vol
mean_rv_iv_period = train[["rv_1w", "rv_1m", "rv_3m", "log_iv"]].mean()
f1_cols = ["rv_1w", "rv_1m", "rv_3m", "log_iv"]
f1 = LinearRegression()
f1.fit(train[f1_cols].fillna(mean_rv_iv_period), train["target"])
valid["f1"] = f1.predict(valid[f1_cols].fillna(mean_rv_iv_period))
print("F1 coefficients:", dict(zip(f1_cols, f1.coef_.round(4))), "intercept:", f1.intercept_.round(4))

# F2: XGBoost on all 8 features (missing values handled by XGBoost)
f2 = xgb.XGBRegressor(n_estimators=2000, max_depth=3, learning_rate=0.05, early_stopping_rounds=50, random_state=0)
f2.fit(train[features], train["target"], eval_set=[(stop[features], stop["target"])], verbose=False)
valid["f2"] = f2.predict(valid[features])
print("F2 trees kept:", f2.best_iteration)
print("F2 importance:", dict(zip(features, f2.feature_importances_.round(3))))

den = sum((valid["target"] - train["target"].mean()) ** 2)
r2_f0 = 1 - sum((valid["target"] - valid["f0"]) ** 2) / den
r2_f1 = 1 - sum((valid["target"] - valid["f1"]) ** 2) / den
r2_f2 = 1 - sum((valid["target"] - valid["f2"]) ** 2) / den
print(f"out-of-sample R2 (validation, {len(valid)} windows): F0 {r2_f0:.3f} | F1 {r2_f1:.3f} | F2 {r2_f2:.3f}")
valid["se_f0"] = (valid["target"] - valid["f0"]) ** 2
valid["se_f2"] = (valid["target"] - valid["f2"]) ** 2
per_day = valid.groupby("date")[["se_f0", "se_f2"]].mean()
per_day["d"] = per_day["se_f2"] - per_day["se_f0"]
t = per_day["d"].mean() / ((per_day["d"].std()) / np.sqrt(len(per_day)))
print(f"paired squared error F2 - F0: {per_day['d'].mean():.4f}, t {t:.2f} over {len(per_day)} entries")

valid["signal"] = valid["log_iv"] - valid["f2"]
print("share of windows with a BUY signal:", round((valid["signal"] < 0).mean(), 4))
valid["buy"] = valid["signal"] < 0
print("top 10 BUY entry dates:", valid.groupby("date")["buy"].sum().sort_values(ascending=False).head(10).to_dict())
print("median log_iv, not BUY / BUY:", valid.groupby("buy")["log_iv"].median().round(3).to_dict(),
      "| train 5th percentile:", round(train["log_iv"].quantile(0.05), 3))

# ---------------------------------------------------------------
# Step 5: the legs and their entry prices (real bid/ask)
# ---------------------------------------------------------------
liquid["cost_buy"] = liquid["best_offer_c"] + liquid["best_offer_p"]
print("\nmedian straddle cost at the ask vs the mid:", round((liquid["cost_buy"] / liquid["mid"] - 1).median(), 4))
wing_cols = ["date", "secid", "exdate", "cp_flag", "strike", "best_bid", "best_offer", "delta", "optionid", "impl_volatility"]
wings = pd.concat([pd.read_parquet(f, columns=wing_cols) for f in files], ignore_index=True)
wing_nums = ["strike", "best_bid", "best_offer", "delta", "impl_volatility"]
for c in wing_nums:
    wings[c] = wings[c].astype("float64")
wing_exp = wings["date"].map(next_exp)
wings = wings[wings["exdate"] == wing_exp]
wings = wings[(wings["best_bid"] > 0) & (wings["best_offer"] > wings["best_bid"])]
wings = wings.merge(liquid[["date", "secid", "permno"]], on=["date", "secid"])

# short put / short call: |delta| closest to 0.275 within 0.20-0.35, sold at the bid
sp = wings[(wings["delta"].abs().between(0.20, 0.35)) & (wings["cp_flag"] == "P")].copy()
sp_target = 0.275
sp["dist"] = (sp["delta"].abs() - sp_target).abs().copy()
sp["min_dist"] = sp.groupby(["date", "secid"])["dist"].transform("min")
sp = sp[sp["dist"] == sp["min_dist"]]
sc_target = 0.275
sc = wings[(wings["delta"].abs().between(0.20, 0.35)) & (wings["cp_flag"] == "C")].copy()
sc["dist"] = (sc["delta"].abs() - sc_target).abs().copy()
sc["min_dist"] = sc.groupby(["date", "secid"])["dist"].transform("min")
sc = sc[sc["dist"] == sc["min_dist"]]
# long wings: |delta| closest to 0.10 within 0.05-0.15, beyond the short strike, bought at the ask
lp_target = 0.1
lp = wings[(wings["delta"].abs().between(0.05, 0.15)) & (wings["cp_flag"] == "P")]
lp = lp.merge(sp[["date", "secid", "strike"]], on=["date", "secid"], suffixes=("", "_sp"))
lp = lp[lp["strike"] < lp["strike_sp"]].copy()
lp["dist"] = (lp["delta"].abs() - lp_target).abs()
lp["min_dist"] = lp.groupby(["date", "secid"])["dist"].transform("min")
lp = lp[lp["dist"] == lp["min_dist"]]
lc_target = 0.1
lc = wings[(wings["delta"].abs().between(0.05, 0.15)) & (wings["cp_flag"] == "C")]
lc = lc.merge(sc[["date", "secid", "strike"]], on=["date", "secid"], suffixes=("", "_sc"))
lc = lc[lc["strike"] > lc["strike_sc"]].copy()
lc["dist"] = (lc["delta"].abs() - lc_target).abs()
lc["min_dist"] = lc.groupby(["date", "secid"])["dist"].transform("min")
lc = lc[lc["dist"] == lc["min_dist"]]
print("legs found: short put", len(sp), "| short call", len(sc), "| long put", len(lp), "| long call", len(lc),
      "| duplicated wings:", int(lp.duplicated(["date", "secid"]).sum()), int(lc.duplicated(["date", "secid"]).sum()))

shorts = sp[["date", "permno", "secid", "strike", "best_bid", "optionid", "impl_volatility"]].merge(sc[["date", "secid", "strike", "best_bid", "optionid", "impl_volatility"]], on=(["date", "secid"]), suffixes=("_sp", "_sc"))
longs = lp[["date", "secid", "strike", "best_offer", "optionid", "impl_volatility"]].merge(lc[["date", "secid", "strike", "best_offer", "optionid", "impl_volatility"]], on=(["date", "secid"]), suffixes=("_lp", "_lc"))
condor = shorts.merge(longs, on=(["date", "secid"]))
condor = condor[condor["strike_sp"] < condor["strike_sc"]].copy()
n_four = len(condor)
condor["received"] = condor["best_bid_sp"] + condor["best_bid_sc"]
condor["paid"] = condor["best_offer_lc"] + condor["best_offer_lp"]
condor["credit"] = condor["received"] - condor["paid"]
condor = condor[condor["credit"].round(10) > 0].copy()       # rounded: an exact-zero credit is dropped
condor["put_wing"] = condor["strike_sp"] - condor["strike_lp"]
condor["call_wing"] = condor["strike_lc"] - condor["strike_sc"]
condor["max_loss"] = np.maximum(condor["put_wing"], condor["call_wing"]) - condor["credit"]
print("condors with all four legs:", n_four, "| credit > 0:", len(condor),
      "| median credit / max loss:", round((condor["credit"] / condor["max_loss"]).median(), 3))

legs = liquid[["permno", "date", "secid", "strike", "optionid_c", "optionid_p"]].merge(condor[["date", "secid", "optionid_sp", "optionid_sc", "optionid_lp", "optionid_lc", "strike_sp", "strike_sc", "strike_lp", "strike_lc"]], on=(["date", "secid"]), how="left")
print("windows saved to data/legs.parquet:", len(legs), "| with a condor:", int(legs["optionid_sp"].notna().sum()))
legs.to_parquet("data/legs.parquet")

# ---------------------------------------------------------------
# Step 6: hold to expiry, delta-hedged every day at the close
# ---------------------------------------------------------------
# Black-Scholes delta, r = 0, each leg's ENTRY implied vol
def bs_delta(S, K, T, sigma, cp):
    T = np.maximum(T, 0.000001)
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    call_delta = pd.Series(norm.cdf(d1), index=S.index)
    put_delta = pd.Series((norm.cdf(d1) - 1), index=S.index)
    if cp == "C":
        return call_delta
    else:
        return put_delta

# one window by hand first (entry 2016-01-19, permno 10104, strike 34.5)
w = liquid[(liquid["date"] == "2016-01-19") & (liquid["permno"] == 10104)]
path = stock[(stock["permno"] == 10104) & (stock["date"].between("2016-01-19", "2016-02-19"))].copy()
path["T"] = ((pd.Timestamp("2016-02-19") - path["date"]).dt.days) / 365
path["d_c"] = bs_delta(path["prc"], 34.5, path["T"], 0.274978, "C")
path["d_p"] = bs_delta(path["prc"], 34.5, path["T"], 0.244345, "P")
path["pos"] = path["d_c"] + path["d_p"]
path["h"] = -path["pos"].where((path["date"] != "2016-02-19"), 0)
path["hedge_pnl"] = path["h"] * path["prc"] * path["ret"].shift(-1)
path["half_spread"] = (path["ask"] - path["bid"]) / (path["ask"] + path["bid"])
path["hedge_costs"] = ((path["h"] - path["h"].shift(1).fillna(0)).abs()) * path["prc"] * path["half_spread"]
pnl = (abs((path["prc"].iloc[-1]) - 34.5)) - (w["best_offer_c"].iloc[0] + w["best_offer_p"].iloc[0]) + path["hedge_pnl"].sum() - path["hedge_costs"].sum()
print(f"\nhand check: hedge P&L {path['hedge_pnl'].sum():.4f}, hedge cost {path['hedge_costs'].sum():.4f}, P&L {pnl:.4f}, return {pnl / 2.11:.4f}")

# every window: daily delta hedge from entry to t_last
wins = liquid.merge(condor[["date", "secid", "strike_sp", "strike_sc", "strike_lp", "strike_lc", "impl_volatility_sp", "impl_volatility_sc", "impl_volatility_lp", "impl_volatility_lc", "credit", "max_loss"]], on=["date", "secid"], how="left")
entry_dates = sorted(liquid["date"].unique())
paths = []
results = []
for d in entry_dates:
    win = wins[wins["date"] == d]
    t_end = win["t_last"].iloc[0]
    p = stock[stock["permno"].isin(win["permno"]) & stock["date"].between(d, t_end)].copy()
    p = p.merge(win[["permno", "strike", "exdate", "impl_volatility_c", "impl_volatility_p", "strike_sp", "strike_sc", "strike_lp", "strike_lc", "impl_volatility_sp", "impl_volatility_sc", "impl_volatility_lp", "impl_volatility_lc"]], on="permno")
    p["prc"] = p.groupby("permno")["prc"].ffill()                # a day with no price: carry the last one
    p["T"] = ((p["exdate"] - p["date"]).dt.days) / 365
    # straddle
    p["d_c"] = bs_delta(p["prc"], p["strike"], p["T"], p["impl_volatility_c"], "C")
    p["d_p"] = bs_delta(p["prc"], p["strike"], p["T"], p["impl_volatility_p"], "P")
    p["pos"] = p["d_c"] + p["d_p"]
    # condor
    p["d_sp"] = bs_delta(p["prc"], p["strike_sp"], p["T"], p["impl_volatility_sp"], "P")
    p["d_sc"] = bs_delta(p["prc"], p["strike_sc"], p["T"], p["impl_volatility_sc"], "C")
    p["d_lp"] = bs_delta(p["prc"], p["strike_lp"], p["T"], p["impl_volatility_lp"], "P")
    p["d_lc"] = bs_delta(p["prc"], p["strike_lc"], p["T"], p["impl_volatility_lc"], "C")
    p["pos_condor"] = -p["d_sp"] + p["d_lp"] - p["d_sc"] + p["d_lc"]
    # shares held = minus the position delta (0 on t_last); P&L = shares x price x NEXT day's return;
    # cost = shares traded x price x half the quoted spread (missing spread: the window's median)
    p["h_condor"] = -p["pos_condor"].where((p["date"] != t_end), 0)
    p["hedge_pnl_condor"] = p["h_condor"] * p["prc"] * p.groupby("permno")["ret"].shift(-1)
    p["half_spread_condor"] = (p["ask"] - p["bid"]) / (p["ask"] + p["bid"])
    p["half_spread_condor"] = p["half_spread_condor"].fillna(p.groupby("permno")["half_spread_condor"].transform("median"))
    p["hedge_costs_condor"] = ((p["h_condor"] - p.groupby("permno")["h_condor"].shift(1).fillna(0)).abs()) * p["prc"] * p["half_spread_condor"]
    p["h"] = -p["pos"].where((p["date"] != t_end), 0)
    p["hedge_pnl"] = p["h"] * p["prc"] * p.groupby("permno")["ret"].shift(-1)
    p["half_spread"] = (p["ask"] - p["bid"]) / (p["ask"] + p["bid"])
    p["half_spread"] = p["half_spread"].fillna(p.groupby("permno")["half_spread"].transform("median"))
    p["hedge_costs"] = ((p["h"] - p.groupby("permno")["h"].shift(1).fillna(0)).abs()) * p["prc"] * p["half_spread"]
    p["entry"] = d
    paths.append(p[["entry", "permno", "date", "hedge_pnl", "hedge_costs", "hedge_pnl_condor", "hedge_costs_condor"]])
    s = p.groupby("permno").agg(
        hedge_pnl=("hedge_pnl", "sum"),
        hedge_costs=("hedge_costs", "sum"),
        S_T=("prc", "last"),
        hedge_pnl_condor=("hedge_pnl_condor", "sum"),
        hedge_costs_condor=("hedge_costs_condor", "sum")
    )
    res = win.merge(s, on=("permno"))
    res["payoff"] = (res["S_T"] - res["strike"]).abs()
    res["premium"] = res["best_offer_c"] + res["best_offer_p"]
    res["pnl"] = res["payoff"] - res["premium"] + res["hedge_pnl"] - res["hedge_costs"]
    res["ret"] = res["pnl"] / res["premium"]                     # straddle: P&L / premium paid
    res["payoff_condor"] = -np.maximum(res["strike_sp"] - res["S_T"], 0) + np.maximum(res["strike_lp"] - res["S_T"], 0) - np.maximum(res["S_T"] - res["strike_sc"], 0) + np.maximum(res["S_T"] - res["strike_lc"], 0)
    res["pnl_condor"] = res["credit"] + res["payoff_condor"] + res["hedge_pnl_condor"] - res["hedge_costs_condor"]
    res["ret_condor"] = res["pnl_condor"] / res["max_loss"]      # condor: P&L / max loss
    results.append(res)
R = pd.concat(results, ignore_index=True)
P = pd.concat(paths, ignore_index=True)
print("windows:", len(R), "| no final price:", int(R["S_T"].isna().sum()),
      "| median hedge cost / premium:", round((R["hedge_costs"] / R["premium"]).median(), 4),
      "| median hedge cost / max loss (condor):", round((R["hedge_costs_condor"] / R["max_loss"]).median(), 4))

# ---------------------------------------------------------------
# Step 7: the pre-registered test (validation 2016-2020, main windows)
# ---------------------------------------------------------------
R_main = R[~R["earn_in"]]
R_main = R_main.merge(valid[["date", "secid", "signal"]], on=["date", "secid"], how="left")
R_main = R_main[R_main["date"] > "2016-01-01"]
print(f"\nvalidation: {len(R_main)} windows on {R_main['date'].nunique()} entries, missing signal {int(R_main['signal'].isna().sum())}")
# one number per entry day = the equal-weight mean return of that leg's windows
always_buy = R_main.groupby("date")["ret"].mean()
sig_buy = R_main[R_main["signal"] < 0].groupby("date")["ret"].mean()
always_sell = R_main.groupby("date")["ret_condor"].mean()
sig_sell = R_main[R_main["signal"] > 0].groupby("date")["ret_condor"].mean()

def tstat(x):
    x = x.dropna()
    t = x.mean() / ((x.std()) / np.sqrt(len(x)))
    return t

for name, s in [("always_buy", always_buy), ("sig_buy", sig_buy), ("always_sell", always_sell), ("sig_sell", sig_sell)]:
    print(f"{name:12s} entries {s.notna().sum():3d}  mean {s.mean():.4f}  t {tstat(s):.2f}")

paired_buy = sig_buy - always_buy
paired_sell = sig_sell - always_sell
print(f"paired buy  {paired_buy.mean():.4f}  t {tstat(paired_buy):.2f}  entries {paired_buy.notna().sum()}")
print(f"paired sell {paired_sell.mean():.4f}  t {tstat(paired_sell):.2f}  entries {paired_sell.notna().sum()}")
# the paired mean without its best year
paired_buy_nona = paired_buy.dropna()
pnl_year_buy = paired_buy_nona.groupby(paired_buy_nona.index.year).sum()
best_pnl_year_buy = pnl_year_buy.idxmax()
mean_pnl_exbest_buy = paired_buy_nona[paired_buy_nona.index.year != best_pnl_year_buy].mean()
pnl_year_sell = paired_sell.groupby(paired_sell.index.year).sum()
best_pnl_year_sell = pnl_year_sell.idxmax()
mean_pnl_exbest_sell = paired_sell[paired_sell.index.year != best_pnl_year_sell].mean()
print(f"paired buy without its best year ({best_pnl_year_buy}): {mean_pnl_exbest_buy:.4f}")
print(f"paired sell without its best year ({best_pnl_year_sell}): {mean_pnl_exbest_sell:.4f}")

# arm 2: the regime switch, all entries 2003-2020
R_all = R[~R["earn_in"]]
E = pd.DataFrame({"date": sorted(R_all["date"].unique())})
E["me_prev"] = E["date"] - pd.offsets.MonthEnd(1)
E["p1"] = E["me_prev"].map(ps["p_stress"])                     # p(stress) at the month end before entry
E["p0"] = (E["me_prev"] - pd.offsets.MonthEnd(1)).map(ps["p_stress"])
E["buy2"] = ((E["p1"] > 0.5) & (E["p0"] <= 0.5))              # just switched into stress
drops = ps[(ps["p_stress"] <= 0.5) & (ps["p_stress"].shift(1) > 0.5)].index
E["sell2"] = False                                             # the 3 entries after a switch back to calm
for d0 in drops:
    win_drop = [d0, d0 + pd.offsets.MonthEnd(1), d0 + pd.offsets.MonthEnd(2)]
    E.loc[(E["me_prev"].isin(win_drop)) & (E["p1"] <= 0.5), "sell2"] = True
print("\narm 2 buy entries:", [x.date().isoformat() for x in E[E["buy2"]]["date"]])
print("arm 2 sell entries:", [x.date().isoformat() for x in E[E["sell2"]]["date"]])
buy_all = R_all.groupby("date")["ret"].mean()
sell_all = R_all.groupby("date")["ret_condor"].mean()
arm2_buy = buy_all[buy_all.index.isin(E[E["buy2"]]["date"])]
arm2_sell = sell_all[sell_all.index.isin(E[E["sell2"]]["date"])]
print(f"arm 2 buy  entries {len(arm2_buy)}  mean {arm2_buy.mean():.4f}  t {tstat(arm2_buy):.2f}  (all entries {buy_all.mean():.4f}, t {tstat(buy_all):.2f})")
print(f"arm 2 sell entries {len(arm2_sell)}  mean {arm2_sell.mean():.4f}  t {tstat(arm2_sell):.2f}  (all entries {sell_all.mean():.4f}, t {tstat(sell_all):.2f})")

R_save = R.merge(valid[["date", "secid", "signal"]], on=["date", "secid"], how="left")
R_save["buy2"] = R_save["date"].isin(E[E["buy2"]]["date"])
R_save["sell2"] = R_save["date"].isin(E[E["sell2"]]["date"])
R_save.to_parquet("data/R.parquet")
P.to_parquet("data/paths.parquet")

# ---------------------------------------------------------------
# Step 8: the risk report, one number per entry (the daily version: daily_risk.py)
# ---------------------------------------------------------------
print()
risk_report("paired buy", paired_buy)
risk_report("always buy", always_buy)
risk_report("sig buy", sig_buy)
risk_report("always sell", always_sell)
risk_report("sig sell", sig_sell)
risk_report("arm 2 buy", arm2_buy)
risk_report("arm 2 sell", arm2_sell)
worst = R.loc[R["ret_condor"].idxmin(), ["date", "permno", "earn_in", "payoff_condor", "hedge_pnl_condor", "credit", "max_loss", "ret_condor"]]
print(f"\nworst condor window: {worst['ret_condor']:.2f} x max loss | condor windows below -1: {int((R['ret_condor'] < -1).sum())} of {int(R['ret_condor'].notna().sum())}")
print(worst.to_string())

# ---------------------------------------------------------------
# Step 9: the earnings windows on their own (descriptive, no model)
# ---------------------------------------------------------------
R_earn = R[R["earn_in"]]
R_earn_v = R_earn[R_earn["date"] > "2016-01-01"]
print(f"\nearnings windows: {len(R_earn)}, with a condor {int(R_earn['ret_condor'].notna().sum())}")
for name, rows, col in [("buy, all years", R_earn, "ret"), ("sell, all years", R_earn, "ret_condor"),
                        ("buy, validation", R_earn_v, "ret"), ("sell, validation", R_earn_v, "ret_condor")]:
    s = rows.groupby("date")[col].mean()
    print(f"earnings {name:17s} mean {s.mean():.4f}  t {tstat(s):.2f}")

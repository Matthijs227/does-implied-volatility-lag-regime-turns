# Zero-cost check (NOT pre-registered; added after the result, to find where the loss comes from).
# The same windows and capital as vol_test.py, but every trade at the mid: the entry at the mid on the entry day
# instead of the fill, and no hedge cost. Run after daily_risk.py's inputs exist (vol_test.py + step 5 of data_prep).
#   straddle   zero-cost P&L = P&L + (premium paid - mid value on day 0) + hedge costs
#   condor     zero-cost P&L = P&L + (mid credit on day 0 - credit received) + hedge costs
import numpy as np
import pandas as pd

R = pd.read_parquet("data/R.parquet")
P = pd.read_parquet("data/paths.parquet")
legs = pd.read_parquet("data/legs.parquet")
Q = pd.read_parquet("data/daily/")
Q["mid"] = (Q["best_bid"] + Q["best_offer"]) / 2

W = R[(~R["earn_in"]) & ((R["date"] > "2016-01-01") | R["buy2"] | R["sell2"])]
W = W.merge(legs[["date", "permno", "optionid_sp", "optionid_sc", "optionid_lp", "optionid_lc"]], on=["date", "permno"], how="left")
# mids on the entry day
w = W.rename(columns={"date": "entry"})
for leg in ["c", "p", "sp", "sc", "lp", "lc"]:
    w = w.merge(Q[["optionid", "date", "mid"]].rename(columns={"optionid": "optionid_" + leg, "date": "entry", "mid": "m_" + leg}),
                on=["optionid_" + leg, "entry"], how="left")
w["V_st0"] = w["m_c"] + w["m_p"]
w["V_co0"] = -w["m_sp"] + w["m_lp"] - w["m_sc"] + w["m_lc"]
print("windows", len(w), "| day-0 mid missing: straddle", int(w["V_st0"].isna().sum()),
      "condor", int((w["V_co0"].isna() & w["pnl_condor"].notna()).sum()))
w["entry_cost_st"] = w["premium"] - w["V_st0"]
w["entry_cost_co"] = -(w["V_co0"] + w["credit"])
w["pnl0_st"] = w["pnl"] + w["entry_cost_st"] + w["hedge_costs"]
w["pnl0_co"] = w["pnl_condor"] + w["entry_cost_co"] + w["hedge_costs_condor"]
w["r0_st"] = w["pnl0_st"] / w["premium"]
w["r0_co"] = w["pnl0_co"] / w["max_loss"]
w["r_entry_st"] = w["entry_cost_st"] / w["premium"]
w["r_hedge_st"] = w["hedge_costs"] / w["premium"]
w["r_entry_co"] = w["entry_cost_co"] / w["max_loss"]
w["r_hedge_co"] = w["hedge_costs_condor"] / w["max_loss"]

def leg(rows, col):
    s = rows.dropna(subset=[col]).groupby("entry")[col].mean()
    return s.mean(), s.mean() / (s.std() / np.sqrt(len(s))), len(s)

V = w[w["entry"] > "2016-01-01"]
legs_def = {"always_buy": (V, "st"), "sig_buy": (V[V["signal"] < 0], "st"),
            "always_sell": (V, "co"), "sig_sell": (V[V["signal"] > 0], "co"),
            "arm2_buy": (w[w["buy2"]], "st"), "arm2_sell": (w[w["sell2"]], "co")}
rows = []
for name, (r, k) in legs_def.items():
    m1, t1, n = leg(r, "ret" if k == "st" else "ret_condor")
    m0, t0, _ = leg(r, "r0_" + k)
    rows.append([name, n, m1, t1, m0, t0, leg(r, "r_entry_" + k)[0], leg(r, "r_hedge_" + k)[0]])
out = pd.DataFrame(rows, columns=["leg", "entries", "at_bid_ask", "t", "zero_cost", "t0", "entry_spread", "hedge_cost"])
print(out.round(4).to_string(index=False))
for name, sig, col in [("buy", V[V["signal"] < 0], "r0_st"), ("sell", V[V["signal"] > 0], "r0_co")]:
    a = sig.dropna(subset=[col]).groupby("entry")[col].mean()
    b = V.dropna(subset=[col]).groupby("entry")[col].mean()
    gap = (a - b).dropna()
    print(f"paired {name} at zero cost: {gap.mean():.4f}, t {gap.mean() / (gap.std() / np.sqrt(len(gap))):.2f}, entries {len(gap)}")

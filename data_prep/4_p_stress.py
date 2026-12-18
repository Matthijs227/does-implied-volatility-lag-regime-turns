# Step 4 of the data build: p(stress) for every month end 2003-2020, the regime model of
# do-factor-payoffs-change-between-market-regimes (its step 3, unchanged).
# Run from the repo folder:  python data_prep/4_p_stress.py
# Input:  data/regime_inputs.parquet (step 3)
# Output: data/p_stress.parquet, index = month end, column p_stress
#   2-state Gaussian HMM on monthly VIX, Baa minus 10-year credit spread and the market's 12-month return, data from
#   1990. Refit every January on all months before that year; each month gets its FILTERED probability (the rows up
#   to and including that month only). Stress = the state with the higher mean VIX, re-identified at every refit.
#   hmmlearn may print "Model is not converging" on a few refits; it does not change the result.
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

regime = pd.read_parquet("data/regime_inputs.parquet")
full = regime.set_index("eom")[["vix", "credit", "mkt_12m"]].dropna()
p = {}
for year in range(2003, 2021):
    past = full[full.index.year < year]
    hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=0)
    hmm.fit(past.values)
    vix_stress = np.argmax(hmm.means_[:, 0])
    for m in full.index[full.index.year == year]:
        upto = full[full.index <= m]
        p[m] = hmm.predict_proba(upto.values)[-1, vix_stress]
p_stress = pd.Series(p).to_frame("p_stress")
p_stress.to_parquet("data/p_stress.parquet")
print(len(p_stress), "months,", int((p_stress["p_stress"] > 0.5).sum()), "in stress")

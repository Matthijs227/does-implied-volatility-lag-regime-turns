# Does implied volatility lag the regime turns?

**Result:** no edge, on real bid/ask quotes. Over 2016-2020, an XGBoost forecast of each stock's realized volatility was no better than the option's implied volatility alone (out-of-sample R² 0.590 vs 0.595), and trading the gap between them did not beat simply buying or selling volatility on every stock. Both plain strategies lose money, and the loss is the trading cost: priced at the mid with free hedging, buying and selling volatility both come out at about zero, and the model's picks add nothing even there (paired t -0.02 and -0.43). A second rule, buying volatility when a regime model switches into stress and selling it after the switch back to calm, also fails (5 events per leg). The test was pre-registered on 2026-11-25, before any option data was pulled.

This is the third study on the same US stock panel, after [does-option-skew-predict-stock-returns](https://github.com/Matthijs227/does-option-skew-predict-stock-returns) and [do-factor-payoffs-change-between-market-regimes](https://github.com/Matthijs227/do-factor-payoffs-change-between-market-regimes), whose regime model supplies p(stress) here.

## Hypothesis

Implied volatility is anchored on **recent** volatility, so it lags the turn in both directions:

- **Into stress:** implied sits below the realized volatility that follows, so **buy** volatility.
- **Back to calm:** implied sits above the realized volatility that follows, so **sell** volatility.

Who loses: option sellers who keep pricing off calm recent volatility as a shock starts, and buyers who keep paying up for protection after the storm has passed. A machine-learning forecast of each stock's coming realized volatility should show **when** implied is behind.

## Pre-registration (2026-11-25, before any option data)

| | |
|---|---|
| signal | implied volatility minus the ML forecast of realized volatility over the option's life: < 0 (implied cheap) buy volatility, > 0 (implied rich) sell volatility |
| forecast | XGBoost; target = log realized volatility over the option's life; features = past realized volatility over 1 week, 1 month, 3 months and 1 year, implied volatility, jump count (days beyond 3 sd in the past year), days to the next earnings date, p(stress) from the regime study. Train before 2013, early stopping 2013-2015, validation 2016-2020 |
| buy leg | at-the-money straddle, bought at the ask, delta-hedged daily at the close with the stock (stock bid/ask cost included) |
| sell leg | defined risk only: iron condor, short ~25-30 delta put and call, long ~10 delta wings, at real bid/ask, delta-hedged daily |
| prices | every leg at its real OptionMetrics bid/ask, never an interpolated surface |
| universe | stocks whose ATM straddle bid/ask is at most 10% of its mid at entry |
| benchmarks | each leg must beat the plain version on the same stocks and dates: always-buy, always-sell |
| pass | t >= 2 on the monthly P&L at bid/ask, AND a paired beat of its benchmark, AND it still holds with the best year left out |
| second arm | the regime model's stress/calm switch, scored separately on all 2003-2020 entries |
| earnings | option windows with an earnings date inside are studied separately |
| risk | risk report with daily P&L: worst day, expected shortfall 1% and 5%, worst month, maximum drawdown, the mean without the best year, a year-block bootstrap. Limit: max loss 5% of capital per driver |
| holdout | 2021 to 2025-08 stays sealed |

Choices made after the data pull but **before any result**, all written into the code header with their dates:

- **Timing (11-27):** month-end chains gave either 20-25 or 41-60 day options, never ~30. Entry moved to the first trading day after each monthly expiry, buying the next monthly expiry (24-35 days), held to expiry: back-to-back, no overlap (Goyal and Saretto, 2009). The universe is the previous month-end's, known at entry.
- **Legs (11-27):** short strikes = the option with |delta| closest to 0.275 (within 0.20-0.35), wings closest to 0.10 (within 0.05-0.15).
- **Hedge (11-27):** each leg's Black-Scholes delta from its entry implied volatility, rebalanced at every close.
- **Returns (11-27):** straddle P&L / premium paid; condor P&L / max loss ("return on the money you could lose").
- **Second arm rule (11-27):** buy volatility at the first entry after p(stress) crosses above 0.5; sell volatility at the three entries after it crosses back below 0.5, while it stays below.
- **Rate (12-14):** r = 0 in the delta. This one came after the forecast result in Table 1, before any trading result.

Later amendments in the header (11-26, 12-09, 12-13) define a version 2 with new data. They do not change this test.

## Data

- **Options:** OptionMetrics IvyDB US via WRDS. At each entry day, every contract of each stock's next standard monthly expiry with 0.02 <= |delta| <= 0.98: bid, ask, implied volatility, delta, open interest. Real quotes only (bid > 0, ask > bid). 215 entry days, 2003-02-24 to 2020-12-21.
- **Daily option quotes** for every leg in the validation years and the second arm's earlier entries (72 entries), for the daily risk figures.
- **Stocks:** CRSP daily price, return, closing bid/ask (hedge cost) and cumulative price factor, from 2002. The universe is the panel of the earlier studies (common shares, primary listing, price >= $5, larger than the smallest 20% each month), then the liquid-straddle filter.
- **Earnings dates:** Compustat quarterly report dates (rdq), linked through CCM.
- **Windows:** 105,967 stock-entries after dropping windows with a stock split inside or a delisting before expiry. 37,295 have an earnings date inside and are studied separately. That leaves **68,672 main windows**; validation 2016-2020 holds 19,401 of them over 60 entries (median 324 a month). A condor needs enough strikes: 50% of main windows have one, 12-16% a year in 2003-2006 and 72-81% in 2015-2020.
- **2021-2025 is held out and has not been opened.**

## Method

- **Forecasts**, fitted on the training years only: F0 = linear on log implied volatility alone ("implied minus its average premium": the one to beat), F1 = linear on past realized volatility (1w, 1m, 3m) and log implied volatility, F2 = XGBoost on all 8 features (max depth 3, learning rate 0.05, early stopping 50). Signal = log implied volatility minus F2's forecast.
- **Entry:** straddle bought at the ask. Condor: short strikes sold at the bid, wings bought at the ask, kept only if the credit is positive; max loss = the wider wing minus the credit.
- **Hedge:** Black-Scholes delta (r = 0, entry implied volatility), rebalanced daily at the close. Cost = shares traded x price x half the stock's quoted spread. Dividends enter through the stock's return. No commissions, borrow fees or short rebate.
- **Exit:** held to expiry, settled on the final stock price.
- **Scoring:** each entry's mean return over its windows; t over entries. Paired = per entry, the signal leg minus its benchmark on the same date.
- **Daily marks:** each leg at the mid every day, the real fill on the entry day and the payoff on the last day, so each window's days add up to its P&L exactly (checked to 1e-13).

## Results

**Table 1: the forecast** (validation 2016-2020, 19,401 windows)

| | out-of-sample R² |
|---|---|
| F0: implied volatility alone | 0.595 |
| F1: linear, past realized + implied | 0.592 |
| F2: XGBoost, 8 features | 0.590 |

Paired squared error, F2 minus F0, per entry: +0.0022, t 1.10 over 60 entries (F2 slightly worse). F0's slope on log implied volatility is 1.00 with intercept -0.140: implied minus a constant premium. XGBoost's importance: implied volatility 0.748, 3-month realized 0.126, everything else 0.012-0.041 (p(stress) 0.024). Only 2.7% of windows get a buy signal, bunched in calm months (six of the top ten buy dates are in 2017), not at stress turns. Their median implied volatility is 13.4%, below the training set's 5th percentile (18.0%): a tree cannot forecast below its lowest leaf, so very low implied volatility turns into "buy" by construction.

**Table 2: the pre-registered test** (validation, mean return per entry at bid/ask)

| leg | entries | mean | t | paired vs benchmark | t | without best year (2018) |
|---|---|---|---|---|---|---|
| always-buy (straddle) | 60 | -3.68% | -1.67 | | | |
| signal buy | 42 | -3.82% | -1.08 | +0.49% | 0.24 | -1.28% |
| always-sell (condor) | 60 | -6.70% | -6.31 | | | |
| signal sell | 60 | -6.80% | -6.47 | -0.10% | -1.57 | -0.14% |

**The test fails on every count.** Neither signal leg is positive, neither beats its benchmark, and the buy leg's small positive gap turns negative without 2018.

**Table 3: the second arm** (all entries 2003-2020)

| leg | entries (events) | mean | t | all entries, same leg |
|---|---|---|---|---|
| buy on the switch into stress | 5 (5) | -6.19% | -0.87 | -6.47% |
| sell after the switch back to calm | 15 (5) | -6.33% | -3.54 | -5.78% |

Buy entries: 2007-08-20, 2015-02-23, 2015-09-21, 2019-01-22, 2020-03-23. The sell entries come in 5 runs of three, so their t of -3.54 rests on about 5 independent events. **Fails both legs.**

**Table 4: risk, one number per entry** (validation, 60 entries; paired buy has 42)

| | mean | Sharpe | worst entry | ES 5% | max drawdown | without best year | bootstrap share <= 0 |
|---|---|---|---|---|---|---|---|
| always-buy | -3.68% | -0.75 | -30.7% (2020-07-20) | -26.3% | -234% | -4.76% (2018) | 0.998 |
| signal buy | -3.82% | -0.57 | -42.8% (2016-07-18) | -38.2% | -156% | -6.22% (2018) | 0.916 |
| paired buy gap | +0.49% | 0.13 | -22.8% (2016-07-18) | -21.0% | -62% | -1.28% (2018) | 0.327 |
| always-sell | -6.70% | -2.82 | -28.3% (2019-07-22) | -25.9% | -385% | -7.74% (2020) | 1.000 |
| signal sell | -6.80% | -2.89 | -28.3% (2019-07-22) | -25.9% | -391% | -7.87% (2020) | 1.000 |

Drawdowns are sums of per-entry returns, in units of one entry's capital (premium or max loss).

**Table 5: risk, one number per trading day** (validation, 1,259 days; signal buy trades on 881)

| | mean / day | t | worst day | ES 5% | ES 1% | bootstrap share <= 0 |
|---|---|---|---|---|---|---|
| always-buy | -0.18% | -1.84 | -16.3% (2020-03-02) | -5.4% | -9.4% | 0.984 |
| signal buy | -0.18% | -1.01 | -27.6% (2018-02-07) | -9.1% | -14.3% | 0.887 |
| always-sell | -0.32% | -5.21 | -16.6% (2016-06-24) | -6.4% | -9.1% | 1.000 |
| signal sell | -0.32% | -5.25 | -16.6% (2016-06-24) | -6.5% | -9.1% | 1.000 |

**Table 6: earnings windows** (studied separately, no model; mean return per entry, t)

| | buy, all years | sell, all years | buy, validation | sell, validation |
|---|---|---|---|---|
| main windows | -6.47% (-6.86) | -5.78% (-11.00) | -3.68% (-1.67) | -6.70% (-6.31) |
| earnings windows | -2.46% (-2.96) | -8.57% (-11.56) | -1.26% (-0.70) | -8.52% (-7.90) |

**Table 7: the same trades at zero cost** (not pre-registered; added after the result to locate the loss). Entry at the mid instead of the fill, hedging free; same windows, same capital.

| leg | at bid/ask | t | at the mid, free hedge | t | entry spread | hedge cost |
|---|---|---|---|---|---|---|
| always-buy | -3.68% | -1.67 | +0.05% | 0.02 | 2.86% | 0.88% |
| signal buy | -3.82% | -1.08 | -0.64% | -0.18 | 2.23% | 0.95% |
| always-sell | -6.70% | -6.31 | -0.69% | -0.64 | 5.47% | 0.54% |
| signal sell | -6.80% | -6.47 | -0.71% | -0.67 | 5.55% | 0.54% |

Paired at zero cost: buy -0.03% (t -0.02), sell -0.02% (t -0.43).

## Reading

- **Implied volatility already contains the forecast.** Four horizons of past volatility, jumps, earnings timing and the market regime add nothing to implied volatility out of sample; implied alone scores best. The model forecasts realized volatility well (R² 0.59) but no better than the market's own forecast, which is already in the price.
- **The loss is the cost, and there is no edge underneath it.** Crossing the spread costs a straddle buyer about 3.7% of the premium per month and a condor seller about 6% of the max loss. Remove that and both sides are at zero, with or without the model.
- **Hedged short volatility loses on whipsaw, not on one-way crashes.** 2020 was the condors' best year in validation (sum of entry returns -0.30, against -1.24 in 2018), and the entry into the crash (2020-02-24) made +10.6% on condors and +70% on straddles: the hedge keeps up with a move in one direction. The worst condor entries are back-and-forth months (2019-07-22, 2016-06-20, 2018-10-22, 2018-01-22). The worst day (2016-06-24, the Brexit result) is a gap, and it is not in the worst entry: the 2019-07-22 entry lost 28.3% without one day in the worst eight.
- **In stress, hundreds of condors are one bet.** In the 2019-07-22 entry, 88% of its 116 condors lost (the average entry: 59%). Treated as one driver under a 5%-of-capital limit, a typical entry of about 240 condors with a median max loss of $370 each needs about $1.8 million of capital. Spreading across names does not fix that; only offsetting long and short volatility, weighted by vega, would.
- **Max loss is not the risk of a hedged condor.** The options are capped, the stock hedge is not, and it cannot react to a gap. The worst window lost 8.5 times its max loss: $1-wide wings on a $40 stock (max loss $0.80), a hedge of 0.64 shares bought as the stock rose toward the short call, then a 22.6% earnings gap down. 442 of 54,196 condor windows lost more than their max loss.
- **The signal's buy leg is too thin to read.** It holds 2.7% of windows, its gap changes sign without 2018, and its membership depends on XGBoost tie and binning noise: an independent copy of the code that ordered the rows differently got a buy-leg mean of -3.03% instead of -3.82%.
- **Earnings: the buyer owns the jump.** Held to expiry, straddles lose less on earnings windows than on ordinary months (validation -1.26%, t -0.70), and condors lose more (-8.52%): implied volatility rises into the report and collapses after it, but a hedged condor eats the gap.

## Limitations

- One validation path: 2016-2020, 60 entries. The second arm rests on about 5 events per leg. The holdout has not been opened.
- Costs are the closing half-spread only. No commissions: at one-straddle size, the per-order minimum on about 20 hedge trades a month would dominate. No borrow fee or short rebate on the stock.
- r = 0 in the delta, and each leg's delta uses its entry implied volatility, not the day's.
- Windows with a split inside or a delisting before expiry are dropped, which uses information from after entry. The 93 delistings are often cash takeovers, the worst case for a seller, so the drop flatters the sell leg.
- Liquidity disappears on stress turns: the fewest liquid straddles were on 2015-08-24 (106) and 2020-03-23 (115), exactly when a buy-into-stress rule wants to trade.
- Before 2011, few stocks have enough strikes for a condor (12-16% of windows in 2003-2006), so buy-versus-sell comparisons are not read for those years.
- One bad CRSP quote (2009-12-08: bid 5.91, ask 47.24) inflates one window's hedge cost. Replacing extreme spreads with each window's median changes no validation number at four decimals.
- Daily marks use mids; a missing daily quote (at most 22 per leg) carries the last mid forward.
- Table 7 and the readings built on it were added after the pre-registered result.

## Next

Version 2 (amendments in the code header, written before any version-2 data) adds new data rather than a new model: dealer gamma from open interest, smile features (SABR, SSVI), cross-strike mispricing and vol-of-vol, with the volatility premium (log realized minus log implied) as the target. Every arm is reported, and a pass has to hold in the sealed 2021-2025 holdout.

## Reproduce

Needs a WRDS account with OptionMetrics, CRSP, Compustat and the JKP global factor data (for the stock universe). Data cannot be redistributed, so none is included. The regime inputs are public and downloaded by step 3.

```
pip install -r requirements.txt
set WRDS_USERNAME=your_username
# put the JKP USA download at data/jkp_usa.parquet (columns listed in data_prep/1_prep_panel.py)
python data_prep/1_prep_panel.py
python data_prep/2_pull_options_stocks_earnings.py
python data_prep/3_regime_inputs.py
python data_prep/4_p_stress.py
python vol_test.py
python data_prep/5_pull_daily_quotes.py
python daily_risk.py
python zero_cost_check.py
```

`vol_test.py` runs the forecast, the legs, the hedging, the tests, the monthly risk and the earnings windows (about 2 minutes). It saves the legs it used, so the daily quote pull (step 5) comes after it. The option pull in step 2 takes a few hours and can be restarted. Steps 1, 3 and 4 are the same as in the regime study; hmmlearn prints "Model is not converging" on a few yearly refits, which does not change the result. Public data can be revised after the fact, so a fresh download of the regime inputs may move p(stress) slightly.

Checked before release: on the original data the scripts reproduce every number above exactly (the window table, the daily paths and the contracts are identical, and each window's daily P&L adds up to its total within 1e-13), and test pulls of one month of option chains, one year of stock data, the earnings dates and one entry of daily quotes match the original files.

## Credits

Research question, hypothesis, pre-registration and analysis code (`vol_test.py`, `daily_risk.py`, `risk_tools.py`): Matthijs Kok. The data scripts in `data_prep/` and `zero_cost_check.py` were written with AI assistance, as was the tidying of comments and print layout in the analysis code. No data is redistributed (WRDS licence).

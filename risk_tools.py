import pandas as pd
import numpy as np

def risk_report(name, pnl, per_year=12):
    pnl=pnl.dropna()
    mean= pnl.mean()
    sd= pnl.std()
    sharpe= mean/sd*np.sqrt(per_year)
    t= mean/(sd/len(pnl)**0.5)
    worst_month= pnl.min()
    which_month= pnl.idxmin()
    k= round(0.05*len(pnl))
    es= pnl.nsmallest(k).mean()
    k1=max(1,round(0.01*len(pnl)))
    es1=pnl.nsmallest(k1).mean()
    pnl_total= pnl.cumsum()
    max_pnl= pnl_total.cummax()
    drawdown= pnl_total-max_pnl
    max_drawdown= drawdown.min()
    pnl_year= pnl.groupby(pnl.index.year).mean()
    best_pnl_year= pnl_year.idxmax()
    mean_pnl_exbest= pnl[pnl.index.year!=best_pnl_year].mean()
# black bootstrap
    rng= np.random.default_rng(0)
    years= pnl_year.index
    draws=[]
    for i in range(2000):
        pick= rng.choice(years,size=len(years),replace=True)
        parts= []
        for y in pick:
            parts.append(pnl[pnl.index.year==y])
        draws.append(pd.concat(parts).mean())
    share_neg= (np.array(draws)<=0).mean()
    print(f"{name:10s} mean {mean:.4f} sd {sd:.4f} Sharpe {sharpe:.2f} t {t:.2f}")
    print(f"   worst {worst_month:.4f} ({which_month.date()}) | ES5% {es:.4f} | ES1% {es1:.4f}| maxDD {max_drawdown:.4f}")
    print(f"   ex best {best_pnl_year} {mean_pnl_exbest:.4f} | boot share<=0 {share_neg:.3f}")

"""Continuous accounts, frozen policies and a genuine one-entry multiyear buy-and-hold."""
import numpy as np


def statistics(f):
    v=f.equity.to_numpy();ex=(f.log_return-f.rf).iloc[1:].to_numpy()
    std=ex.std(ddof=1) if len(ex)>1 else np.nan
    return dict(total_return=float(v[-1]/v[0]-1),excess_sharpe=float(np.sqrt(252)*ex.mean()/std) if std>0 else float('nan'),
        max_drawdown=float((1-v/np.maximum.accumulate(v)).max()))

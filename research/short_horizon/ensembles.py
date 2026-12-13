"""Fixed (untrained) ensembles over frozen allocator agents.

Every member sees the observation of the ensemble's own account and proposes a
mix of the three experts; an aggregator returns one mix.  The env receives the
action 2*mix-1, which mixing() maps back to exactly that mix.
Protocol: prompts/weekly_ensemble_experiment_20261105.json.
"""
import numpy as np
from research.forecast_signal.data import events


def daily_total_returns(p):
    """Simple close-to-close total returns, same dividend/split handling as forecast features."""
    closes=p.closes[:,:31];div,split=events(p);r=np.zeros_like(closes)
    with np.errstate(divide='ignore',invalid='ignore'):
        r[1:]=(closes[1:]+div[1:])*split[1:]/closes[:-1]-1
    return np.where(np.isfinite(r),r,0.)

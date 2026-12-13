"""Inference-only equivalents of frozen research features; no torch or Gym imports."""
import numpy as np
import pandas as pd

ISSUER = {'SBERP':'SBER', 'TATNP':'TATN', 'RTKMP':'RTKM', 'SNGSP':'SNGS'}


class LiquidCashView:
    def __init__(self, account): self.account = account
    def __getattr__(self, name): return getattr(self.account, name)
    @property
    def cash(self):
        a = self.account
        return a.cash + a.units[-1] * a.p.closes[a.i, -1]
    @property
    def rows(self): return self.account.stock_rows
    def weights(self):
        weights = self.account.weights().copy(); weights[-1] = 0.
        return weights


def observation(a, scale, ranks=None):
    p, i = a.p, a.i
    eligible = p.eligible[i, :12]; count = eligible.sum()
    frame = pd.DataFrame(np.where(eligible[:, None], p.features[i, :12, :4], np.nan))
    ranked = np.nan_to_num(2 * (frame.rank(axis=0, method='average').to_numpy() - 1) / max(count - 1, 1) - 1, nan=0.)
    weights = a.weights()
    x = np.c_[ranked, eligible, weights[:12]]
    eq = max(a.equity(p.closes[i]), 1.)
    market = np.clip((p.market_features[i] - scale.market_mean) / scale.market_std, -5, 5)
    since = next((n for n, row in enumerate(reversed(a.rows)) if row['orders']), len(a.rows))
    state = [a.cash/eq, a.receivable/eq, 1-eq/a.peak, a.billing.due/eq, eq/a.costs.capital,
             abs(weights).sum(), min(since,60)/60, weights[:12].sum()]
    old_tail = np.clip(np.r_[market, state], -10, 10).astype(np.float32)
    base = np.clip(np.r_[x.ravel(), old_tail, a.costs.slippage/.001, a.costs.commission/.003], -10, 10).astype(np.float32)
    return np.r_[base, p.fx_features[i], p.calendar_features[i]].astype(np.float32)


def trade_target(a, weights):
    if weights.sum() == 0:
        return weights if np.any(a.units) else None
    return weights if abs(weights - a.weights()).sum() >= .20 else None


def decode(p, i, action, temperature=4.):
    action = np.asarray(action, float).reshape(-1)
    if action.shape != (12,) or not np.isfinite(action).all() or temperature <= 0:
        raise ValueError('Invalid policy preferences')
    available = p.eligible[i, :12]; weights = np.zeros(len(p.tickers))
    if not available.any(): return weights
    score = temperature * np.clip(action, -1, 1)
    raw = np.where(available, np.exp(score-score[available].max()), 0.)
    groups = {}
    for j in np.flatnonzero(available):
        groups.setdefault(ISSUER.get(p.tickers[j],p.tickers[j]), []).append(j)
    names = list(groups); group_raw = np.array([raw[groups[n]].sum() for n in names])
    cap = max(.4, 1/len(names)); assigned = np.zeros(len(names)); free = np.ones(len(names), bool); remaining = 1.
    while free.any():
        proposed = remaining * group_raw[free] / group_raw[free].sum(); excess = proposed > cap+1e-12
        if not excess.any():
            assigned[free] = proposed; break
        ids = np.flatnonzero(free)[excess]; assigned[ids] = cap; free[ids] = False; remaining -= cap*len(ids)
    for weight,name in zip(assigned,names):
        ids = groups[name]; weights[ids] = weight*raw[ids]/raw[ids].sum()
    return weights

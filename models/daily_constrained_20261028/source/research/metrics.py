import numpy as np
ANN=252

def _sharpe(x: np.ndarray) -> float:
    """Годовой Sharpe по дневным лог-доходностям x."""
    if len(x) < 2:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 1e-12 else 0.0

def summarize(log):
    d=log.iloc[1:]
    eq=log.equity.to_numpy(float)
    row=dict(total_return=float(eq[-1]/eq[0]-1),excess_sharpe=_sharpe((d.log_return-d.rf).to_numpy()),
             max_drawdown=float((1-eq/np.maximum.accumulate(eq)).max()),
             orders=int(d.orders.sum()),commission_rub=float(d.commission.sum()),
             service_rub=float(d.service.sum()),slippage_rub=float(d.slippage.sum()),
             borrow_rub=float(d.borrow.sum()),dividend_accrued_rub=float(d.dividend_accrued.sum()),
             ending_receivable_rub=float(log.receivable.iloc[-1]),halted=bool(d.halted.any()))
    for regime in ('bear','flat','bull'):
        s=d[d.regime==regime]
        row[regime+'_excess']=_sharpe((s.log_return-s.rf).to_numpy())
        row[regime+'_days']=len(s)
    return row

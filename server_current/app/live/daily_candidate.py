import numpy as np
from live.features import ISSUER, LiquidCashView

NORMAL_FLOOR=.90
BEAR_FLOOR=.60
HOLD_TOLERANCE=.015
CASH_LIMIT=.05
CASH_TARGET=.005

def decide(view,proposal,action):
    action=np.asarray(action,float).reshape(-1)
    if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError('Two finite timing/exposure actions required')
    intensity=float(np.clip(action[0],-1,1))
    if intensity<=0:return None
    exposure=float((np.clip(action[1],-1,1)+1)/2)
    current=view.weights()
    # No manual 20% gate or calendar delay. Zero turnover is an explicit learned
    # action; positive actions interpolate toward the learned stock proposal.
    return current+intensity*(exposure*proposal-current)


def market_reference(p):
    daily=np.zeros((len(p.dates),12));daily[1:]=np.diff(p.total_index[:,:12],axis=0)
    available=np.zeros_like(daily,dtype=bool);available[1:]=p.eligible[:-1,:12]
    simple=np.expm1(daily)
    return np.log1p(np.sum(np.where(available,simple,0.),axis=1)/np.maximum(available.sum(1),1))


def is_bear(reference, i):
    """Both past 20 and 60 session basket returns are negative at signal close."""
    if i < 60:
        return False
    return bool(np.sum(reference[i-19:i+1]) < 0 and np.sum(reference[i-59:i+1]) < 0)


def guarded_target(current, proposal, desired, bearish):
    """Enforce the target floor even if the learned controller chooses hold.

    No synthetic fill: callers still execute at the next tradable open with lots.
    """
    current = np.asarray(current, float)
    proposal = np.asarray(proposal, float)
    floor = BEAR_FLOOR if bearish else NORMAL_FLOOR
    target = current.copy() if desired is None else np.asarray(desired, float).copy()
    if target.shape != proposal.shape or not np.isfinite(target).all():
        raise ValueError('Invalid target')
    target[-1] = 0.
    stock = float(target[:-1].sum())
    # A hold with small lot/price deviations does not trigger daily top-ups.
    if desired is None and stock >= floor - HOLD_TOLERANCE:
        return None, False, floor
    if stock < floor and proposal[:-1].sum() > 1e-12:
        target[:-1] += (floor-stock) * proposal[:-1] / proposal[:-1].sum()
        return target, True, floor
    return (None if desired is None else target), False, floor


def lot_aware_proposal(panel, i, proposal, equity):
    """Pick up to five inexpensive lots, retaining model preference and issuer caps."""
    candidates=[j for j in range(12) if panel.eligible[i,j] and panel.closes[i,j]>0 and proposal[j]>0]
    affordable=[j for j in candidates if panel.closes[i,j]*panel.lots[j]<=.005*equity]
    ordered=sorted(affordable, key=lambda j: -proposal[j]) if len(affordable)>=3 else sorted(
        candidates,key=lambda j:panel.closes[i,j]*panel.lots[j])
    chosen=[];names=set()
    for j in ordered:
        name=ISSUER.get(panel.tickers[j],panel.tickers[j])
        if name not in names:
            chosen.append(j);names.add(name)
        if len(chosen)==5:break
    result=np.zeros(len(proposal))
    if not chosen:return result
    remaining=1.;free=list(chosen);cap=max(.4,1/len(chosen))
    while free:
        denom=sum(proposal[j] for j in free)
        over=[j for j in free if remaining*proposal[j]/denom>cap]
        if not over:
            for j in free:result[j]=remaining*proposal[j]/denom
            break
        for j in over:result[j]=cap;remaining-=cap;free.remove(j)
    return result


def cash_guard_target(current, proposal, desired, cash_fraction):
    """If observed cash exceeds 5%, direct excess to stocks, aiming at 0.5%.

    Signal uses observed cash only, not the next day's fund or stock availability.
    Real execution can fall short because of lots, price gaps or halted trading.
    """
    current=np.asarray(current,float)
    proposal=np.asarray(proposal,float)
    if not np.isfinite(cash_fraction) or cash_fraction < -1e-9:
        raise ValueError('Invalid cash fraction')
    if cash_fraction <= CASH_LIMIT:
        return desired,False
    target=current.copy() if desired is None else np.asarray(desired,float).copy()
    target[-1]=0.
    needed=min(1.,float(current[:-1].sum())+max(0.,float(cash_fraction)-CASH_TARGET))
    additional=needed-float(target[:-1].sum())
    if additional>1e-12 and proposal[:-1].sum()>1e-12:
        target[:-1]+=additional*proposal[:-1]/proposal[:-1].sum()
        return target,True
    return desired,False


def protect_unavailable_fund(current,proposal,desired,fund_fraction,receivable_fraction):
    """Avoid an observable cash surplus when the fund is unavailable at signal time."""
    target=np.asarray(current if desired is None else desired,float).copy()
    target[-1]=0.
    projected=max(0.,1.-fund_fraction-receivable_fraction-float(target[:-1].sum()))
    if projected<=CASH_LIMIT or proposal[:-1].sum()<=1e-12:return desired,False
    wanted=max(0.,min(1.,1.-fund_fraction-receivable_fraction-CASH_TARGET))
    delta=wanted-float(target[:-1].sum())
    if delta>0:
        target[:-1]+=delta*proposal[:-1]/proposal[:-1].sum()
        return target,True
    return desired,False


def target(panel, account, proposal, control, role, reference, funded):
    view=LiquidCashView(account); current=view.weights()
    wanted=decide(view,proposal,control)
    if wanted is not None and role=='td3_daily' and funded:
        wanted=current+.5*(wanted-current)
    wanted,_,_=guarded_target(current,proposal,wanted,is_bear(reference,account.i))
    equity=account.equity(panel.closes[account.i]);cash=account.cash/equity
    liquid=lot_aware_proposal(panel,account.i,proposal,equity)
    if not panel.tradable[account.i,-1]:
        fund=account.units[-1]*panel.closes[account.i,-1]/equity
        wanted,_=protect_unavailable_fund(current,liquid,wanted,fund,account.receivable/equity)
    if cash>.05 and current[:-1].sum()<.2 and liquid.sum()>0:
        wanted,_=cash_guard_target(current,liquid,None,cash)
    else:wanted,_=cash_guard_target(current,liquid,wanted,cash)
    return wanted,liquid

import numpy as np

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

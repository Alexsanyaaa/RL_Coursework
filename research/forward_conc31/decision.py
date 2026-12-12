"""Monthly decision of the concentrated agents without torch: features, observation, ensemble, top-6 weights.

Mirrors research.short_horizon.server31 (Env31._obs, Mean, decode) and pit_selector.Data features.
Inputs follow the research panel layout (31 stocks + fund column).  The account state is a small dict
(weights over 32 columns, nav, peak), so the live engine can supply it from its own ledger.
"""
import json
from pathlib import Path
import numpy as np
from research.forecast_signal.data import build,events
from research.forward_weekly.runtime import Actor

N=31


class Features:
    def __init__(self,p,rules):
        self.p=p;f=build(p);get=lambda c:f.values[:,:,f.names.index(c)];n=len(p.dates);tickers=list(p.tickers[:N])
        if tickers!=rules['tickers']:raise ValueError('Ticker order differs from the package')
        div,_=events(p);price=np.where(p.closes[:,:N]>0,p.closes[:,:N],np.nan)
        cum=np.cumsum(div,axis=0);dy=np.zeros((n,N));dy[252:]=(cum[252:]-cum[:-252])/price[252:]
        self.stock=np.stack([get('tr21'),get('tr63'),get('tr252'),get('vol63'),np.nan_to_num(np.clip(dy,0,.5)),
                             np.tile([t in rules['preferred'] for t in tickers],(n,1)).astype(float)],axis=-1)


class Agent:
    def __init__(self,package,algo):
        package=Path(package);m=json.loads((package/'manifest.json').read_text(encoding='utf8'));a=m['agents'][algo]
        self.rules=m['rules'];self.temp=float(a['temperature']);self.actors=[Actor(package/'actors'/n) for n in a['actors']]
        z=np.load(package/'normalization.npz');self.norm=(z['mean'],z['std'],z['mmean'],z['mstd'])

    def observation(self,p,feats,i,state):
        mean,std,mmean,mstd=self.norm;w=np.asarray(state['weights'],float);nav=max(state['nav'],1.);x=np.zeros((N,7))
        el=p.eligible[i,:N].astype(bool);x[el,:6]=(feats.stock[i,el]-mean)/std;x[:,6]=w[:N]
        m=(p.market_features[i]-mmean)/mstd
        return np.clip(np.r_[x.reshape(-1),m,[w[:N].sum(),w[-1],1-nav/state['peak']]],-10,10).astype(np.float32)

    def scores(self,obs):return np.mean([np.clip(a(obs),-1,1) for a in self.actors],0)

    def target(self,p,i,scores):
        r=self.rules;w=np.zeros(len(p.tickers));ids=[j for j in range(N) if p.eligible[i,j]]
        if not ids:return w
        sc=np.asarray(scores,float);ids=sorted(ids,key=lambda j:-sc[j])[:r['top_k']]
        z=self.temp*np.clip(sc[ids],-1,1);raw=np.exp(z-z.max());groups={}
        for k,j in enumerate(ids):groups.setdefault(r['issuer'].get(p.tickers[j],p.tickers[j]),[]).append(k)
        names=list(groups);gr=np.array([raw[groups[n]].sum() for n in names]);cap=max(r['issuer_cap'],1/len(names))
        assigned=np.zeros(len(names));free=np.ones(len(names),bool);rem=1.
        while free.any():
            prop=rem*gr[free]/gr[free].sum();ex=prop>cap+1e-12
            if not ex.any():assigned[free]=prop;break
            idx=np.flatnonzero(free)[ex];assigned[idx]=cap;free[idx]=False;rem-=cap*len(idx)
        for wt,n in zip(assigned,names):ks=groups[n];w[[ids[k] for k in ks]]=wt*raw[ks]/raw[ks].sum()
        return w

    def decide(self,p,feats,i,state):
        """Target weights and whether to trade (20% change filter, or no stocks held)."""
        obs=self.observation(p,feats,i,state);sc=self.scores(obs);t=self.target(p,i,sc);w=np.asarray(state['weights'],float)
        trade=float(np.abs(t[:N]-w[:N]).sum())>=self.rules['change_filter'] or not state.get('holds_stocks',w[:N].sum()>0)
        return dict(target=t,trade=bool(trade),scores=sc,observation=obs)

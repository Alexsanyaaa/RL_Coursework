"""Offline-only. Read settled sessions from a read-only mount. No broker client."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone, timedelta
from html import escape
import json, hashlib, sys, os
app=Path(__file__).resolve().parent
models=app/'models'
anchor='2026-11-05'
launch='2026-12-13'
def write(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(data,encoding='utf-8')
    temp.replace(path)

def market(feed,state):
    meta=json.loads((feed/'manifest.json').read_text())
    with np.load(feed/'panel.npz',allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    div=json.loads((feed/'dividends.json').read_text())['panel']
    if meta['asof']!=a['dates'][-1] or meta!=json.loads((feed/'manifest.json').read_text()):
        raise ValueError('Feed update in progress')
    frozen=state/'market.npz'
    if frozen.exists():
        with np.load(frozen,allow_pickle=False) as z:
            n=len(z['dates'])
            if not np.array_equal(a['dates'][:n],z['dates']) or not np.array_equal(a['tickers'],z['tickers']):
                raise ValueError('Inconsistent history or symbol order')
            for k in a:
                if k!='tickers':a[k][:n]=z[k]
            div={**json.loads(str(z['div'])),**{k:v for k,v in div.items() if int(k)>=n}}
    p=SimpleNamespace(**a)
    p.tickers=tuple(p.tickers.tolist())
    if p.tickers[-1]!='LQDT':raise ValueError('Fund changed')
    p.tickers=p.tickers[:-1]+('LQDT@',)
    p.dates=p.dates.astype('datetime64[D]')
    p.shortable=None
    p.fx_raw=p.calendar_features=np.zeros((len(p.dates),2))
    p.lots=p.daily_lots[-1].copy()
    p.dividends={int(i):[(j,float(x),np.datetime64(d)) for j,x,d in v] for i,v in div.items() if int(i)<len(p.dates)}
    p.split_events=[(i,np.datetime64(d),f) for i,d,f in json.loads((app/'splits.json').read_text())]
    if not np.all(np.diff(p.dates)>np.timedelta64(0,'D')):raise ValueError('Invalid dates')
    if not np.isfinite(p.closes).all() or np.any(p.closes<=0):raise ValueError('Invalid prices')
    return p,a,div

def run(p,start,agent,algo):
    # The simulation is open-ended. A finite end on the latest candle would liquidate on every close.
    a=TraderAccount(p,start,len(p.dates),.0005)
    log=[]
    clocks={'2026-11-06':{'ppo':'15:24','sac':'15:21','td3':'15:25'}[algo],'2026-12-07':'10:05'}
    minutes=json.loads((app/'minutes.json').read_text())
    fills=None
    while True:
        i=a.i
        decision=None
        target=None
        if (i-start)%21==0 and not a.halted:
            state=dict(weights=a.weights(),nav=a.equity(p.closes[i]),peak=a.peak,holds_stocks=bool(a.units[:31].any()))
            d=agent.decide(p,features,i,state)
            if d['trade']:target=d['target']
            decision=dict(signal=bool(d['trade']),weights={p.tickers[j]:round(float(d['target'][j]),10) for j in np.argsort(-d['target']) if d['target'][j]>0})
        r=a.rows[-1]
        log.append(dict(fills=fills,date=str(p.dates[i]),decision=decision,units={p.tickers[j].rstrip('@'):int(a.units[j]) for j in np.flatnonzero(a.units)},
                        halted=bool(a.halted),**{k:round(float(r[k]),8) for k in ['equity','cash','receivable','commission','slippage','service','dividend_accrued','dividend_paid','orders','drawdown']}))
        if i==len(p.dates)-1:break
        k=i+1
        day=str(p.dates[k])
        fills=None
        if day not in clocks:
            a.advance(target)
            continue
        prices=minutes[day][clocks[day]]
        before=a.units.copy()
        opened=p.opens[k].copy()
        try:
            for j,t in enumerate(p.tickers):
                symbol=t.rstrip('@')
                if before[j] or (target is not None and target[j]):
                    if symbol not in prices:raise ValueError('Missing minute price '+symbol)
                if symbol in prices:p.opens[k,j]=prices[symbol]
            a.advance(target)
            fills=dict(time=clocks[day],changes=[dict(ticker=p.tickers[j].rstrip('@'),quantity=int(delta),
                       price=round(float(p.opens[k,j]*(1+np.sign(delta)*.0005)),8))
                       for j,delta in enumerate(a.units-before) if delta])
        finally:
            p.opens[k]=opened
    return log

def publish(data, state):
    import statistics, math
    dest=(state/'public')/'portfolios.json'
    dest.parent.mkdir(exist_ok=True)
    dest.parent.chmod(0o755)
    with np.load(state/'market.npz',allow_pickle=False) as z:
        prices=dict(zip(z['tickers'],z['closes'][-1]))
        dates=z['dates'].astype('datetime64[D]')
        rate=z['rate']
    result=dict(portfolios=[],daily=[],comparison=[])
    for algo in ['SAC','PPO','TD3']:
        role='paper64_'+algo.lower()
        log=data['accounts'][algo+' · 64']
        r=log[-1]
        decision=next(x for x in reversed(log) if x['decision'])
        eq=r['equity']
        prev=log[-2]['equity'] if len(log)>1 else None
        pos=[]
        for t,n in r['units'].items():
            price=float(prices[t])
            pos.append(dict(ticker=t,quantity=n,price=price,value=price*n,weight=price*n/eq))
        series=[]
        start=len(dates)-len(log)
        for i,v in enumerate(log):
            result['daily'].append(dict(role=role,date=v['date'],equity=v['equity']))
            if i:
                j=start+i
                days=int((dates[j]-dates[j-1])/np.timedelta64(1,'D'))
                series.append(math.log(v['equity']/log[i-1]['equity'])-math.log1p(rate[j-1]*days/365))
        sd=statistics.stdev(series) if len(series)>1 else 0
        sharpe=math.sqrt(252)*statistics.mean(series)/sd if sd else None
        result['comparison'].append(dict(strategy=role,asof=r['date'],sessions=len(series),equity=eq,total_return=eq/100000-1,
                                         excess_sharpe=sharpe,max_drawdown=max(x['drawdown'] for x in log)))
        result['portfolios'].append(dict(role=role,virtual=True,paper=True,replay=[dict(date=x['date'],**x['fills']) for x in log if x['fills']],asof=r['date'],signal_date=decision['date'],
            target=decision['decision']['weights'],trade=decision['decision']['signal'],halted=r['halted'],equity=eq,
            total_profit=eq-100000,total_return=eq/100000-1,day_profit=eq-prev if prev else None,day_return=eq/prev-1 if prev else None,
            cash=r['cash'],instruments=len(pos),shares=sum(r['units'].values()),receivable=r['receivable'],positions=pos,
            fees=sum(x['commission']+x['service']+x['slippage'] for x in log),dividends_received=sum(x['dividend_paid'] for x in log)))
    write(dest,json.dumps(result,allow_nan=False))
    dest.chmod(0o644)

if __name__=='__main__':
    feed,state=map(Path,sys.argv[1:])
    state.mkdir(exist_ok=True)
    file=state/'ledger-nov.json'
    old=json.loads(file.read_text()) if file.exists() else None
    digest=hashlib.sha256((models/'manifest.json').read_bytes()+(app/'minutes.json').read_bytes()).hexdigest()
    if old and old['manifest']!=digest:raise ValueError('Model change')
    meta=json.loads((feed/'manifest.json').read_text())
    if old and old['asof']==meta['asof'] and ((state/'public')/'portfolios.json').exists():
        print('No new close',old['asof']);sys.exit()
    import numpy as np
    from research.forward_conc31.decision import Agent, Features
    from research.trader_expansion.account import TraderAccount
    manifest=json.loads((models/'manifest.json').read_text())
    for name,h in manifest['files'].items():
        path=(models if name=='normalization.npz' else models/'actors')/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError(name)
    p,arrays,div=market(feed,state)
    start=list(p.dates.astype(str)).index(anchor)
    if start+1<len(p.dates) and str(p.dates[start+1])!='2026-11-06':raise ValueError('Unexpected pre-launch session')
    features=Features(p,manifest['rules'])
    data=dict(manifest=digest,anchor=anchor,reconstructed=launch,asof=str(p.dates[-1]),calculated=datetime.now(timezone.utc).isoformat(),accounts={})
    for algo in ['ppo','sac','td3']:
        agent=Agent(models,algo)
        if len(agent.actors)!=64:raise ValueError('Wrong ensemble size')
        for n in (64,32):
            agent.actors=agent.actors[:n]
            name=f'{algo.upper()} · {n}'
            log=run(p,start,agent,algo)
            if old:
                saved=old['accounts'][name]
                if log[:len(saved)]!=saved:raise ValueError('Previously recorded portfolio changed')
            data['accounts'][name]=log
        del agent
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)
    temp=state/'market.tmp.npz'
    np.savez_compressed(temp,**arrays,div=json.dumps(div))
    temp.replace(state/'market.npz')
    write(file,payload)
    publish(data,state)
    print(data['asof'],len(data['accounts']),'paper accounts')

"""Separate sandbox forward run of the three concentrated ensembles (SAC, PPO, TD3; 16 seeds each).

Reuses the order, ledger and reconciliation machinery of /opt/vkr-sandbox/live unchanged, in its own process,
own journal (/var/lib/vkr-conc31) and own three sandbox accounts.  The existing run is not touched.

python -m research.forward_conc31.live_runner preview|init|once|run --out /var/lib/vkr-conc31/forward --package DIR --snapshot DIR
"""
import argparse
from datetime import datetime,timezone,date
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading

import numpy as np

SANDBOX=Path(os.environ.get('VKR_SANDBOX_ROOT','/opt/vkr-sandbox'))
if str(SANDBOX) not in sys.path:sys.path.insert(0,str(SANDBOX))

import live.engine as E  # noqa: E402  (unchanged server module)
from live.api import ApiError  # noqa: E402
from live.ledger import AccountView  # noqa: E402
from live import feed as server_feed  # noqa: E402
from train.freeze import sha256  # noqa: E402
from common.artifacts import file_lock  # noqa: E402
from sandbox_fixes.order_price import fix_execution  # noqa: E402  (/opt/vkr-sandbox/sandbox_fixes)

from .decision import Agent,Features,N  # noqa: E402
from . import live_feed  # noqa: E402

ROLES=('conc_sac','conc_ppo','conc_td3');ALGO={'conc_sac':'sac','conc_ppo':'ppo','conc_td3':'td3'};FUND=live_feed.FUND


class Models:
    def __init__(self,package):
        self.package=Path(package);m=json.loads((self.package/'manifest.json').read_text(encoding='utf8'))
        for name,digest in m['files'].items():
            path=self.package/('actors/'+name if name.endswith('.npz') and name!='normalization.npz' else name)
            if sha256(path)!=digest:raise ValueError('Changed package file '+name)
        self.agents={r:Agent(self.package,ALGO[r]) for r in ROLES}
        self.definition=dict(roles=list(ROLES),manifest_sha256=sha256(self.package/'manifest.json'),fold=m['fold'],
                             temperatures={r:a.temp for r,a in self.agents.items()},rules=m['rules'])
        self.features=None;self.feature_key=None;self.last={};self.untradable=set()

    def targets(self,store,panel,role,asof):
        key=(len(panel.dates),str(panel.dates[-1]))
        if self.feature_key!=key:self.features=Features(panel,self.agents[role].rules);self.feature_key=key
        a=AccountView(store,role,panel,asof);i=a.i
        state=dict(weights=a.weights(),nav=a.equity(panel.closes[i]),peak=a.peak,holds_stocks=bool(np.any(a.units[:N])))
        d=self.agents[role].decide(panel,self.features,i,state);self.last[role]=d
        digest=hashlib.sha256(d['observation'].tobytes()).hexdigest();target=d['target'].copy()
        for j,t in enumerate(panel.tickers[:N]):  # not tradable now: no new buy, the money stays in LQDT
            if t in self.untradable:target[j]=0.
        return (target if d['trade'] else None),digest


def manifest_factory(models):return lambda:models.definition


class LotFix:
    """Sandbox GetSandboxOrderState reports lotsExecuted in shares for instruments with lot > 1
    (PostSandboxOrder reports lots).  Normalise to lots before the unchanged ledger sees it."""
    def __init__(self,api,engine):self.api=api;self.engine=engine
    def __getattr__(self,name):return getattr(self.api,name)
    def sandbox(self,method,**payload):
        r=self.api.sandbox(method,**payload)
        if method in ('GetSandboxOrderState','PostSandboxOrder') and isinstance(r,dict):
            req,done=int(r.get('lotsRequested',0) or 0),int(r.get('lotsExecuted',0) or 0)
            lot=next((int(v['lot']) for v in self.engine.instruments.values() if v['uid']==r.get('instrumentUid')),1)
            if lot>1 and done>req and done%lot==0:r=dict(r,lotsExecuted=str(done//lot))
            r=fix_execution(r)  # since 09.11 executedOrderPrice may be the price of one share (sandbox_fixes/order_price.py)
        return r


class ConcEngine(E.Engine):
    def __init__(self,folder,package,snapshot,api=None):
        super().__init__(folder,api);self.api=LotFix(self.api,self);self.models=Models(package);self.snapshot=Path(snapshot)

    def data(self,now,refresh=False):
        day=now.astimezone(server_feed.MSK).date().isoformat();folder=self.store.folder/'feed'
        if not self.instruments or self.store.get('instrument_day')!=day:
            tickers=list(json.loads((self.models.package/'manifest.json').read_text(encoding='utf8'))['rules']['tickers'])+[FUND]
            self.instruments={t:self.api.instrument(t) for t in tickers}
            self.store.set('instruments',self.instruments);self.store.set('instrument_day',day)
        meta=folder/'manifest.json'
        # one refresh per settled session (07:00 MSK), not per UTC calendar day
        if refresh or not meta.exists() or json.loads(meta.read_text(encoding='utf8')).get('cutoff')!=live_feed.cutoff(now):
            folder.mkdir(parents=True,exist_ok=True)
            p,cal=live_feed.build(self.api,self.instruments,self.snapshot,now,ApiError,cache=folder/'imoex.csv');live_feed.save(folder,p,cal,now)
        else:p,cal=live_feed.cached(folder,self.snapshot)
        self.marks=dict(zip(p.tickers,p.closes[-1]));return p,cal

    def quotes(self):
        """As the server engine, but a stock without normal limit-order trading is not fatal: it is valued at the last
        close and frozen (no orders) until it trades again."""
        ids=[v['uid'] for v in self.instruments.values()]
        states={s['instrumentUid']:s for s in self.api.call('MarketDataService','GetTradingStatuses',{'instrumentId':ids}).get('tradingStatuses',[])}
        prices=self.api.call('MarketDataService','GetLastPrices',{'instrumentId':ids}).get('lastPrices',[])
        now=self.clock();oldest=now;result={};stamps={}
        for t,inst in self.instruments.items():
            s=states.get(inst['uid'],{})
            if (not s.get('apiTradeAvailableFlag') or not s.get('limitOrderAvailableFlag') or s.get('onlyBestPrice')
                    or s.get('tradingStatus')!='SECURITY_TRADING_STATUS_NORMAL_TRADING'):
                result[t]=None;continue
            rows=[x for x in prices if x.get('instrumentUid')==inst['uid']]
            if len(rows)!=1:result[t]=None;continue
            when=datetime.fromisoformat(rows[0]['time'].replace('Z','+00:00'));price=float(E.value(rows[0]['price']))
            if (now-when).total_seconds()>300:
                book=self.api.call('MarketDataService','GetOrderBook',dict(instrumentId=inst['uid'],depth=1))
                try:
                    bid=float(E.value(book['bids'][0]['price']));ask=float(E.value(book['asks'][0]['price']))
                    when=datetime.fromisoformat(book['orderbookTs'].replace('Z','+00:00'))
                    ok=0<bid<=ask and ask/bid<=1.02;price=(bid+ask)/2
                except (KeyError,IndexError,ValueError):ok=False
                if not ok or not 0<=(now-when).total_seconds()<=300:result[t]=None;continue
            if price<=0:result[t]=None;continue
            oldest=min(oldest,when);result[t]=price;stamps[t]=when.isoformat()
        # Money-market funds (LQDT, SBMM, AKMM) are not tradable in the sandbox since 06.2026: leftover cash then stays cash.
        self.models.untradable={t for t,v in result.items() if v is None}
        try:  # live quotes for the read-only dashboard (the market monitor covers only the legacy 12 tickers)
            from common.artifacts import atomic_json
            atomic_json(self.store.folder/'quotes.json',dict(updated_at=now.isoformat(),error=None,quotes={t:dict(price=v,time=stamps[t],
                previous_close=float(self.marks[t]),close_time=None) for t,v in result.items() if v is not None}))
        except Exception:pass
        for t in self.models.untradable:result[t]=float(self.marks[t])
        self.quote_time=oldest;return result

    def execute_plan(self,role,target,panel,prices,tag):
        cash,receivable,units=self.store.balance(role,panel.tickers);wanted=np.asarray(target,float)
        for j,t in enumerate(panel.tickers[:-1]):  # not tradable now: keep the current position of that stock
            if t in self.models.untradable:wanted[j]=units[j]
        delta=wanted-units;available=cash;required=0.
        for j,t in enumerate(panel.tickers[:-1]):
            if delta[j]>0:required+=delta[j]*float(self.limit_price(t,prices[t],'BUY'))*1.001
            elif delta[j]<0:available+=(-delta[j])*float(self.limit_price(t,prices[t],'SELL'))*.999
        if required+1000>available and units[-1]>0 and FUND not in self.models.untradable:
            sell=min(units[-1],math.ceil((required+1000-available)/(float(self.limit_price(FUND,prices[FUND],'SELL'))*.9995)))
            self.trade(role,FUND,-sell,prices,tag)
        for j in np.argsort(delta[:-1],kind='stable'):
            _,_,current=self.store.balance(role,panel.tickers)
            self.trade(role,panel.tickers[j],wanted[j]-current[j],prices,tag)
        _,_,current=self.store.balance(role,panel.tickers)
        complete=bool(np.all(abs(current[:-1]-wanted[:-1])<1e-8))
        if complete:self.sweep(role,panel,prices,tag)
        return complete

    def sweep(self,role,panel,prices,tag):
        if FUND in self.models.untradable or prices.get(FUND) is None or self.store.get('halt:'+role,False):return
        day=self.clock().astimezone(server_feed.MSK).date().isoformat();marker='sweep_day:'+role
        if self.store.get(marker)==day:return
        cash,_,_=self.store.balance(role,panel.tickers);price=float(self.limit_price(FUND,prices[FUND],'BUY'));lot=int(self.instruments[FUND]['lot'])
        buy=math.floor(max(0.,cash-1000)/(price*1.001)/lot)*lot
        if buy*prices[FUND]>=500:self.trade(role,FUND,buy,prices,tag)
        self.store.set(marker,day)


def install(models):
    """Point the unchanged engine module at this run's roles and model definition (this process only)."""
    E.ROLES=ROLES;E.manifest=manifest_factory(models)


def preview(args):
    engine=ConcEngine(args.out,args.package,args.snapshot);install(engine.models)
    try:
        now=datetime.now(timezone.utc);panel,_=engine.data(now,refresh=True);asof=str(panel.dates[-1]);i=len(panel.dates)-1
        f=Features(panel,engine.models.agents['conc_sac'].rules);state=dict(weights=np.r_[np.zeros(31),1.],nav=1e5,peak=1e5,holds_stocks=False)
        out=dict(asof=asof,sessions_after_snapshot=int((panel.dates>np.datetime64('2026-10-20')).sum()),
                 eligible=int(panel.eligible[i,:31].sum()),targets={})
        for r,a in engine.models.agents.items():
            d=a.decide(panel,f,i,state);out['targets'][r]={panel.tickers[j]:round(float(d['target'][j]),4) for j in np.flatnonzero(d['target']>0)}
        accounts=engine.api.sandbox('GetSandboxAccounts').get('accounts',[]);out['sandbox_accounts_now']=len(accounts)
        print(json.dumps(out,ensure_ascii=False));return 0
    finally:engine.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=('preview','init','once','run','status','stop'))
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--package',type=Path,required=True);ap.add_argument('--snapshot',type=Path,required=True)
    ap.add_argument('--interval',type=int,default=60);ap.add_argument('--start-date',type=date.fromisoformat)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.command=='status':print((a.out/'status.json').read_text(encoding='utf8') if (a.out/'status.json').exists() else 'no run');return 0
    if a.command=='stop':(a.out/'.stop').touch();print('stop requested');return 0
    if a.command=='preview':return preview(a)
    stopped=threading.Event();engine=None
    with file_lock(a.out/'.run.lock'):
        try:
            engine=ConcEngine(a.out,a.package,a.snapshot);install(engine.models)
            if a.command=='init':engine.initialize();print('accounts',engine.store.get('accounts'));return 0
            if not engine.store.get('trial'):
                engine.store.set('trial',dict(start_date=(a.start_date or datetime.now(server_feed.MSK).date()).isoformat(),end_date=None,days=None))
            signal.signal(signal.SIGTERM,lambda *_:stopped.set());(a.out/'.stop').unlink(missing_ok=True)
            while True:
                try:
                    r=engine.step();print(r['updated_at'],r['status'],flush=True)
                except Exception as exc:
                    msg=str(exc) if isinstance(exc,(ApiError,ValueError,RuntimeError)) else type(exc).__name__
                    engine.publish('error',msg);print('[error]',msg,flush=True)
                    if a.command=='once':return 1
                if a.command=='once':return 0
                for _ in range(a.interval):
                    if (a.out/'.stop').exists() or stopped.is_set():break
                    stopped.wait(1)
                if (a.out/'.stop').exists() or stopped.is_set():engine.publish('stopped');return 0
        finally:
            if engine:engine.close()


if __name__=='__main__':raise SystemExit(main())

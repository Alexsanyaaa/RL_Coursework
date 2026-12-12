from datetime import datetime, timedelta, time, timezone
from decimal import Decimal, ROUND_FLOOR
import json
import math
from pathlib import Path
import uuid

import numpy as np

from common.artifacts import atomic_json
from learning_trade.data import ROOT
from live.api import SandboxAPI, ApiError, quotation, value
from live import feed
from live.ledger import accrue, payouts, mark_daily, report, cutoff
from live.policies import ROLES, Policies, manifest
from live.calendar import is_open
from live.store import Store, utcnow
from train.freeze import sha256

DEFAULT_RUN=ROOT/'sandbox_runs/forward_20261026'
TERMINAL={'EXECUTION_REPORT_STATUS_FILL','EXECUTION_REPORT_STATUS_CANCELLED','EXECUTION_REPORT_STATUS_REJECTED'}


def main_session(now):
    local=now.astimezone(feed.MSK)
    return local.weekday()<5 and time(10,5)<=local.time().replace(tzinfo=None)<=time(18,35)


def code_hashes():
    return {p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


class Engine:
    def __init__(self,folder=DEFAULT_RUN,api=None,clock=None):
        self.store=Store(folder); self.api=api or SandboxAPI(); self.models=None
        self.clock=clock or (lambda: datetime.now(timezone.utc)); self.quote_time=None
        self.instruments=self.store.get('instruments',{})

    def close(self):
        self.store.close()

    def market_open(self,now):
        return main_session(now) and is_open(self.api,self.store,now)

    def cash(self,role):
        account=self.store.get('accounts',{})[role]
        result=self.api.sandbox('GetSandboxPositions',accountId=account)
        return sum(float(value(m)) for m in result.get('money',[]) if m.get('currency','').lower()=='rub')

    def fund(self,role,key,amount):
        state=self.store.get('fund:'+key)
        if state and state['status']=='confirmed':
            return
        if state:
            actual=self.cash(role)
            if abs(actual-state['before']-state['amount'])<.01:
                state['status']='confirmed'; self.store.set('fund:'+key,state); return
            raise ApiError('Неизвестен результат пополнения '+role+'; повторное пополнение заблокировано, требуется сверка')
        before=self.cash(role); state=dict(status='unknown',before=before,amount=float(amount),created=utcnow())
        self.store.set('fund:'+key,state)
        account=self.store.get('accounts')[role]
        self.api.sandbox('SandboxPayIn',accountId=account,amount=quotation(amount,'rub'))
        if abs(self.cash(role)-before-float(amount))>=.01:
            raise ApiError('Не подтверждено пополнение '+role)
        state['status']='confirmed'; self.store.set('fund:'+key,state)

    def data(self,now,refresh=False):
        from live.upgrade import data
        return data(self,now,refresh)

    def initialize(self,now=None):
        now=now or self.clock(); config=self.store.get('config')
        if config and config['code_sha256']!=code_hashes():
            orders=self.store.db.execute('SELECT COUNT(*) FROM orders').fetchone()[0]
            plans=self.store.db.execute('SELECT COUNT(*) FROM plans').fetchone()[0]
            dates=self.store.db.execute('SELECT COUNT(DISTINCT date) FROM daily').fetchone()[0]
            if orders or plans or dates>1:
                raise ApiError('Код forward-прогона изменён; требуется отдельный прогон или явная миграция журнала')
            history=self.store.get('pretrade_code_history',[])
            history.append(dict(at=utcnow(),previous=config['code_sha256'],updated=code_hashes()))
            self.store.set('pretrade_code_history',history)
            config['code_sha256']=code_hashes(); self.store.set('config',config)
        if config and config.get('status')=='ready':
            return
        self.api.sandbox('GetSandboxAccounts')
        panel,calendar=self.data(now)
        if config is None:
            config=dict(run_id=str(uuid.uuid4()),created=utcnow(),status='initializing',
                initial_signal_date=str(panel.dates[-1]),capital=100000,roles=list(ROLES),
                model_manifest=manifest(),code_sha256=code_hashes(),sandbox_only=True)
            self.store.set('config',config)
        accounts=self.store.get('accounts',{})
        remote=self.api.sandbox('GetSandboxAccounts').get('accounts',[])
        for role in ROLES:
            name=f"VKR:{config['run_id'][:8]}:{role}"
            if role not in accounts:
                matching=[a for a in remote if a.get('name')==name]
                if len(matching)>1:
                    raise ApiError('Неоднозначное имя виртуального счёта')
                intent='open:'+role
                if matching:
                    account=matching[0]['id']
                elif self.store.get(intent):
                    raise ApiError('Неизвестен результат создания счёта '+role+'; автоматическое повторение заблокировано')
                else:
                    self.store.set(intent,dict(name=name,created=utcnow()))
                    account=self.api.sandbox('OpenSandboxAccount',name=name)['accountId']
                accounts[role]=account; self.store.set('accounts',accounts)
            elif not any(a['id']==accounts[role] for a in remote):
                raise ApiError('Счёт песочницы отсутствует; журнал сохранён. Создайте отдельный новый прогон')
            self.fund(role,'initial:'+role,100000)
            initial=(datetime.fromisoformat(cutoff(config['initial_signal_date']))-timedelta(seconds=1)).isoformat()
            self.store.event('initial:'+role,role,initial,'initial_capital',cash=100000)
        config['status']='ready'; self.store.set('config',config)
        mark_daily(self.store,panel,ROLES,str(panel.dates[-1])); self.publish('ready')

    def reconcile(self):
        accounts=self.store.get('accounts')
        for row in self.store.pending_orders():
            if row['status']=='PREPARED':
                request=json.loads(row['response']).get('request')
                if not request:
                    raise ApiError('Нет сохранённого поручения; автоматическая отправка заблокирована')
                self._post(row['id'],request)
            else:
                response=self.api.sandbox('GetSandboxOrderState',accountId=accounts[row['role']],
                    orderId=row['id'],orderIdType='ORDER_ID_TYPE_REQUEST')
                self.store.apply_order(row['id'],response)
                if response.get('executionReportStatus') not in TERMINAL:
                    self.api.sandbox('CancelSandboxOrder',accountId=accounts[row['role']],orderId=response['orderId'])
                    response=self.api.sandbox('GetSandboxOrderState',accountId=accounts[row['role']],orderId=row['id'],orderIdType='ORDER_ID_TYPE_REQUEST')
                    self.store.apply_order(row['id'],response)
        if self.store.pending_orders():
            raise ApiError('Есть несверенные заявки; новые поручения заблокированы')

    def _post(self,key,request):
        now=self.clock()
        row=self.store.db.execute('SELECT created FROM orders WHERE id=?',(key,)).fetchone()
        created=datetime.fromisoformat(row['created'])
        if (not self.market_open(now) or not 0 <= (now-created).total_seconds() <= 300 or
                datetime.fromisoformat(row['created']).astimezone(feed.MSK).date()!=now.astimezone(feed.MSK).date()):
            with self.store.db:
                self.store.db.execute("UPDATE orders SET status='EXECUTION_REPORT_STATUS_REJECTED' WHERE id=?",(key,))
            return
        with self.store.db:
            self.store.db.execute("UPDATE orders SET status='SENT_UNKNOWN' WHERE id=?",(key,))
        try:
            response=self.api.sandbox('PostSandboxOrder',**request)
        except ApiError as exc:
            if exc.http_status in (400,401,403,404,415,422,429):
                with self.store.db:
                    self.store.db.execute("UPDATE orders SET status='EXECUTION_REPORT_STATUS_REJECTED' WHERE id=?",(key,))
            raise
        self.store.apply_order(key,response)
        # Reconcile final fee/partial-fill information by the request UUID.
        response=self.api.sandbox('GetSandboxOrderState',accountId=request['accountId'],orderId=key,orderIdType='ORDER_ID_TYPE_REQUEST')
        self.store.apply_order(key,response)
        if response.get('executionReportStatus') not in TERMINAL:
            self.reconcile()

    def limit_price(self,ticker,price,direction):
        tick=value(self.instruments[ticker]['minPriceIncrement'])
        if tick<=0:
            raise ApiError('Неизвестен шаг цены '+ticker)
        number=Decimal(str(price))*(Decimal('1.001') if direction=='BUY' else Decimal('.999'))
        return (number/tick).to_integral_value(rounding=ROUND_FLOOR)*tick

    def trade(self,role,ticker,qty,prices,tag):
        if abs(qty)<1e-8:
            return
        now=self.clock()
        if prices.get(ticker) is None:
            raise ApiError('Нет доступной торговой котировки '+ticker)
        if not self.market_open(now):
            raise ApiError('Основная торговая сессия завершена; новые поручения отложены')
        if self.quote_time is None or not 0 <= (now-self.quote_time).total_seconds() <= 300:
            raise ApiError('Перед отправкой требуется обновить котировки')
        instrument=self.instruments[ticker]; lot=int(instrument['lot']); direction='BUY' if qty>0 else 'SELL'
        price=self.limit_price(ticker,prices[ticker],direction)
        cash,_,units=self.store.balance(role,tuple(self.instruments))
        held=units[tuple(self.instruments).index(ticker)]
        if direction=='SELL':
            qty=-min(abs(qty),held)
        else:
            rate=1.0005 if ticker=='TGLD@' else 1.001
            affordable=math.floor(max(0.,cash-.05)/(float(price)*rate)/lot)*lot
            qty=min(qty,affordable)
        lots=int(abs(qty)//lot)
        if not lots:
            return
        ordinal=self.store.db.execute('SELECT COUNT(*) FROM orders WHERE role=? AND ticker=?',(role,ticker)).fetchone()[0]
        key=str(uuid.uuid5(uuid.UUID(self.store.get('config')['run_id']),f'{role}/{tag}/{ticker}/{direction}/{ordinal}'))
        request=dict(accountId=self.store.get('accounts')[role],instrumentId=instrument['uid'],quantity=str(lots),
            direction='ORDER_DIRECTION_'+direction,orderType='ORDER_TYPE_LIMIT',price=quotation(price),
            orderId=key,timeInForce='TIME_IN_FORCE_FILL_AND_KILL',confirmMarginTrade=False)
        self.store.new_order(key,role,ticker,direction,lots,lot,request)
        self._post(key,request)
        cash,_,units=self.store.balance(role,tuple(self.instruments))
        if cash < -.01 or (units < -1e-8).any():
            raise ApiError('Нарушен запрет заёмных денег или коротких позиций')

    def quotes(self):
        ids=[v['uid'] for v in self.instruments.values()]
        states=self.api.call('MarketDataService','GetTradingStatuses',{'instrumentId':ids}).get('tradingStatuses',[])
        status={s['instrumentUid']:s for s in states}
        prices=self.api.call('MarketDataService','GetLastPrices',{'instrumentId':ids}).get('lastPrices',[])
        now=self.clock(); oldest=now
        result={}
        for ticker,instrument in self.instruments.items():
            state=status.get(instrument['uid'],{})
            if (not state.get('apiTradeAvailableFlag') or not state.get('limitOrderAvailableFlag') or state.get('onlyBestPrice')
                    or state.get('tradingStatus')!='SECURITY_TRADING_STATUS_NORMAL_TRADING'):
                # Optional cash sweep must not block the stock portfolios. A
                # missing fund price is allowed only when nobody holds it.
                held=self.store.db.execute('SELECT role,SUM(qty) FROM events WHERE ticker=? GROUP BY role', (ticker,)).fetchall()
                if ticker=='TGLD@' and not any(abs(row[1])>1e-8 for row in held):
                    result[ticker]=None
                    continue
                raise ApiError('Нет основной торговли лимитными заявками '+ticker)
            matching=[p for p in prices if p.get('instrumentUid')==instrument['uid']]
            if len(matching)!=1:
                raise ApiError('Нет котировки '+ticker)
            row=matching[0]; date=datetime.fromisoformat(row['time'].replace('Z','+00:00'))
            price=float(value(row['price']))
            if (now-date).total_seconds()>300:
                # Illiquid stocks may have no recent trade but a live two-sided
                # book. Use its midpoint only with a fresh exchange timestamp.
                book=self.api.call('MarketDataService','GetOrderBook',dict(instrumentId=instrument['uid'],depth=1))
                if book.get('instrumentUid')!=instrument['uid'] or not book.get('orderbookTs') or not book.get('bids') or not book.get('asks'):
                    raise ApiError('Нет свежего двустороннего стакана '+ticker)
                bid=float(value(book['bids'][0]['price']));ask=float(value(book['asks'][0]['price']))
                if not 0<bid<=ask or ask/bid>1.02 or min(int(book[s][0].get('quantity',0)) for s in ('bids','asks'))<=0:
                    raise ApiError('Некорректный или слишком широкий стакан '+ticker)
                date=datetime.fromisoformat(book['orderbookTs'].replace('Z','+00:00'))
                price=(bid+ask)/2
            if not 0 <= (now-date).total_seconds() <= 300:
                raise ApiError('Устарела котировка '+ticker)
            oldest=min(oldest,date)
            if price<=0:
                raise ApiError('Неположительная цена '+ticker)
            result[ticker]=price
        self.quote_time=oldest
        return result

    def audit_positions(self,role,panel):
        remote=self.api.sandbox('GetSandboxPositions',accountId=self.store.get('accounts')[role])
        holdings={p.get('instrumentUid'):float(p.get('balance',0)) for p in remote.get('securities',[])}
        cash,_,units=self.store.balance(role,panel.tickers)
        for j,t in enumerate(panel.tickers):
            if abs(holdings.pop(self.instruments[t]['uid'],0)-units[j])>1e-6:
                raise ApiError('Позиции брокера и журнала разошлись: '+role+' '+t)
        if any(abs(q)>1e-6 for q in holdings.values()):
            raise ApiError('Посторонние позиции на выделенном виртуальном счёте')
        money=sum(float(value(m)) for m in remote.get('money',[]) if m.get('currency','').lower()=='rub')
        if money < cash-.01:
            raise ApiError('На виртуальном счёте меньше денег, чем в сопоставимом журнале')

    def sweep(self,role,panel,prices,tag):
        from live.upgrade import sweep
        return sweep(self,role,panel,prices,tag)

    def execute_plan(self,role,target,panel,prices,tag):
        cash,receivable,units=self.store.balance(role,panel.tickers)
        wanted=np.asarray(target,float); delta=wanted-units
        if not wanted.any() and units[-1]>0:
            self.trade(role,'TGLD@',-units[-1],prices,tag)
            cash,receivable,units=self.store.balance(role,panel.tickers)
            delta=wanted-units
        required=available=0.
        available=cash
        for j,t in enumerate(panel.tickers[:-1]):
            if delta[j]>0: required+=delta[j]*float(self.limit_price(t,prices[t],'BUY'))*1.001
            elif delta[j]<0: available+=(-delta[j])*float(self.limit_price(t,prices[t],'SELL'))*.999
        if required+1000>available and units[-1]>0:
            sell=min(units[-1],math.ceil((required+1000-available)/(float(self.limit_price('TGLD@',prices['TGLD@'],'SELL'))*.9995)))
            self.trade(role,'TGLD@',-sell,prices,tag)
        for j in np.argsort(delta[:-1],kind='stable'):
            _,_,current=self.store.balance(role,panel.tickers)
            self.trade(role,panel.tickers[j],wanted[j]-current[j],prices,tag)
        _,_,current=self.store.balance(role,panel.tickers)
        complete=bool(np.all(abs(current[:-1]-wanted[:-1])<1e-8))
        if complete:self.sweep(role,panel,prices,tag)
        return complete

    def daily_cash_fallback(self,role,panel,asof,prices,tag,now):
        # Once per day, following the regular plan and fund sweep.
        day=now.astimezone(feed.MSK).date().isoformat();marker='daily_fallback_day:'+role
        if self.store.get(marker)==day:return
        cash,receivable,units=self.store.balance(role,panel.tickers)
        equity=cash+receivable+sum(units[j]*prices[t] for j,t in enumerate(panel.tickers) if abs(units[j])>1e-8)
        if equity<=0:raise ApiError('Non-positive portfolio equity')
        if cash/equity>.05:
            self.models.targets(self.store,panel,role,asof)
            ranks=self.models.liquid[(role,asof)]
            from live.features import ISSUER
            ids=sorted([j for j in range(12) if ranks[j]>0 and panel.eligible[panel.dates==np.datetime64(asof),j][0] and prices.get(panel.tickers[j])],key=lambda j:(-ranks[j],j))
            for j in ids:
                cash,receivable,units=self.store.balance(role,panel.tickers)
                equity=cash+receivable+sum(units[k]*prices[t] for k,t in enumerate(panel.tickers) if abs(units[k])>1e-8)
                budget=max(0.,cash-.04*equity)
                group=ISSUER.get(panel.tickers[j],panel.tickers[j])
                group_value=sum(units[k]*prices[panel.tickers[k]] for k in range(12) if ISSUER.get(panel.tickers[k],panel.tickers[k])==group)
                allowance=max(0.,.4*equity-group_value);ticker=panel.tickers[j];lot=int(self.instruments[ticker]['lot'])
                unit_price=float(self.limit_price(ticker,prices[ticker],'BUY'))
                count=min(math.floor(budget/(unit_price*lot*1.001)),math.floor(allowance/(lot*prices[ticker])))
                if count>0:self.trade(role,ticker,count*lot,prices,tag+':cash-fallback')
        self.store.set(marker,day)

    def publish(self,status,error=None):
        snapshot=dict(status=status,updated_at=utcnow(),accounts=self.store.get('accounts',{}),
            comparison=report(self.store),error=error,sandbox_only=True,trial=self.store.get('trial'))
        self.store.set('status',snapshot); atomic_json(self.store.folder/'status.json',snapshot)
        return snapshot

    def step(self,now=None,refresh=False):
        now=now or self.clock()
        trial=self.store.get('trial')
        if trial:
            day=now.astimezone(feed.MSK).date().isoformat()
            if day<trial['start_date']:return self.publish('waiting_start_date')
            if trial.get('end_date') and day>=trial['end_date']:return self.publish('completed')
        self.initialize(now)
        config=self.store.get('config')
        panel,calendar=self.data(now,refresh)
        asof=str(panel.dates[-1]); self.reconcile()
        with self.store.db:
            self.store.db.execute("UPDATE plans SET status='expired' WHERE status='active' AND signal_date<?",(asof,))
        accrue(self.store,panel,calendar,ROLES,asof)
        payouts(self.store,now,self.fund)
        mark_daily(self.store,panel,ROLES,asof)
        if not self.market_open(now):
            return self.publish('waiting_main_session')
        if (now.astimezone(feed.MSK).date()-np.datetime64(asof).astype('datetime64[D]').astype(object)).days>5:
            raise ApiError('Данные для решения устарели')
        if self.models is None:
            self.models=Policies(panel)
        if self.models.definition!=config['model_manifest']:
            raise ApiError('Изменён зафиксированный ансамбль')
        prices=self.quotes()
        for role in ROLES:
            if role.endswith('_daily') and now.astimezone(feed.MSK).date().isoformat() < self.store.get('daily_ensemble_activation_date','9999-12-31'):continue
            if role.endswith('_daily') and asof < '2026-10-28':continue
            if role.endswith('_daily') and asof<self.store.get('daily_activation_signal_date','9999-12-31'):continue
            self.audit_positions(role,panel)
            cash,receivable,units=self.store.balance(role,panel.tickers)
            equity=cash+receivable+sum(units[j]*prices[t] for j,t in enumerate(panel.tickers) if abs(units[j])>1e-8)
            if equity<=50000:
                self.store.set('halt:'+role,True)
            if self.store.get('halt:'+role,False):
                for j,t in enumerate(panel.tickers):self.trade(role,t,-units[j],prices,'halt')
                continue
            key=role+':'+asof
            plan=self.store.db.execute('SELECT * FROM plans WHERE id=?',(key,)).fetchone()
            previous=self.store.db.execute('SELECT signal_date,status FROM plans WHERE role=? ORDER BY signal_date DESC LIMIT 1',(role,)).fetchone()
            # A delayed first launch must still enter every portfolio. After a
            # missed interval use the newest closed data,never an invented past fill.
            elapsed=int(np.count_nonzero(panel.dates>np.datetime64(previous['signal_date']))) if previous else 0
            from live.upgrade import scheduled as should_schedule
            scheduled=should_schedule(role,asof,previous,elapsed,self.store.get('daily_activation_signal_date','9999-12-31'))
            if scheduled and plan is None:
                weights,digest=self.models.targets(self.store,panel,role,asof)
                target=None
                if weights is not None:
                    target=[math.floor(equity*weights[j]/prices[t]/int(self.instruments[t]['lot']))*int(self.instruments[t]['lot']) if weights[j]>0 else 0 for j,t in enumerate(panel.tickers)]
                with self.store.db:
                    self.store.db.execute('INSERT INTO plans VALUES(?,?,?,?,?,?,?,?)',(key,role,asof,utcnow(),
                        json.dumps(weights.tolist()) if weights is not None else None,json.dumps(target) if target is not None else None,
                        'active' if target is not None else 'complete',digest))
                plan=self.store.db.execute('SELECT * FROM plans WHERE id=?',(key,)).fetchone()
            if plan and plan['status']=='active':
                if datetime.fromisoformat(plan['created']).astimezone(feed.MSK).date()!=now.astimezone(feed.MSK).date():
                    with self.store.db:self.store.db.execute("UPDATE plans SET status='expired' WHERE id=?",(key,))
                else:
                    attempts=self.store.get('attempts:'+key,0)+1
                    self.store.set('attempts:'+key,attempts)
                    complete=self.execute_plan(role,json.loads(plan['target']),panel,prices,key)
                    if complete or attempts>=3:
                        with self.store.db:self.store.db.execute('UPDATE plans SET status=? WHERE id=?',('complete' if complete else 'partial',key))
                        if not complete:self.sweep(role,panel,prices,key+':partial-cash')
            else:
                self.sweep(role,panel,prices,key+':cash')
            if role.endswith('_daily'):
                latest=self.store.db.execute('SELECT status FROM plans WHERE id=?',(key,)).fetchone()
                if latest is None or latest['status']!='active':self.daily_cash_fallback(role,panel,asof,prices,key,now)
        return self.publish('running')

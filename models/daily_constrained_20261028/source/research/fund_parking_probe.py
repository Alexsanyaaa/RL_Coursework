"""Frozen-policy fund residual ablation; alternative funds are explicitly risky."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .checksum import sha256
from .context import fold
from .execution_probe import run_case
from .exposure import ExposureAccount
from .fund import FundAccount
from .io import atomic_csv, atomic_json
from .panel import ROOT, load_panel, overlay
from .policies import Prior, daily_controller


class ParkingAccount(FundAccount):
    """Reuse unchanged lot/next-open/fee ledger for one explicitly named fund."""
    def __init__(self,*args,parking=True,reserve=1000.,minimum=500.,**kwargs):
        self.parking,self.reserve,self.minimum=parking,reserve,minimum
        self._parking_only=False
        self._stock_orders=0
        self.stock_rows=[{'orders':0}]
        ExposureAccount.__init__(self,*args,**kwargs)
        if self.p.tickers[-1] not in {'TMON@','TRUR@','TGLD@'}:
            raise ValueError('Unverified fund/fee instrument')

    def _fill(self,target,prices,tradable):
        before=self.units[-1]
        result=super()._fill(target,prices,tradable)
        nominal=abs(self.units[-1]-before)*prices[-1]
        self._fund_turnover+=nominal
        self._fund_slippage+=nominal*self.costs.slippage
        return result

    def advance(self,weights=None):
        old=self.i
        old_units=self.units[-1]
        previous=self.equity(self.p.closes[old])
        self._fund_turnover=self._fund_slippage=0.
        row=super().advance(weights)
        # This strategy issues at most a few fund orders/day; the15-order free limit must hold.
        if row['fund_orders']>15:
            raise ValueError('Fund free-order limit exceeded; tariff model required')
        k=self.i
        price_pnl=old_units*(self.p.opens[k,-1]-self.p.closes[old,-1])+self._opening_units[-1]*(self.p.closes[k,-1]-self.p.opens[k,-1])
        row['fund_price_pnl_rub']=float(price_pnl)
        row['fund_slippage_rub']=float(self._fund_slippage)
        row['fund_net_pnl_rub']=float(price_pnl-self._fund_slippage)
        row['stock_net_pnl_rub']=float(row['equity']-previous-row['fund_net_pnl_rub'])
        row['fund_turnover_rub']=float(self._fund_turnover)
        return row


def fund_panel(base,symbol):
    if symbol=='TMON':
        return base
    folder=ROOT/'data/funds_snapshot_20261026'
    events=json.loads((ROOT/f'data/fund_distributions_20261026/{symbol}.json').read_text(encoding='utf8'))
    if events['response']['dividends']:
        raise ValueError('Fund payouts require explicit cash-flow modelling')
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    item=next(x for x in manifest['instruments'] if x['symbol']==symbol)
    path=folder/f'{symbol}.csv'
    if sha256(path)!=item['sha256']:
        raise ValueError('Fund history changed')
    raw=pd.read_csv(path)
    if not raw.is_complete.all():
        raise ValueError('Incomplete fund candle')
    p=overlay(base,raw)
    p.tickers=(*p.tickers[:-1],item['ticker'])
    return p


def choose(rows):
    frame=pd.DataFrame(rows)
    frame=frame[frame.year.isin([2023,2024,2025])]
    result=[]
    for algorithm in ['ppo','sac','td3']:
        for mode in ['daily','periodic21']:
            cases=frame[(frame.algorithm==algorithm)&(frame.strategy==mode)]
            current=cases[cases.cash_asset=='TMON'].set_index(['year','scenario'])
            candidates=[]
            for symbol in ['TRUR','TGLD']:
                candidate=cases[cases.cash_asset==symbol].set_index(['year','scenario']).loc[current.index]
                delta_return=float((candidate.total_return-current.total_return).mean())
                delta_sharpe=float((candidate.excess_sharpe-current.excess_sharpe).mean())
                delta_dd=float((candidate.max_drawdown-current.max_drawdown).mean())
                stock_share=float(candidate.mean_stock_exposure.mean())
                valid=bool(delta_return>=0 and delta_sharpe>=.03 and delta_dd<=.02
                    and stock_share>=max(.5,float(current.mean_stock_exposure.mean())-.10))
                matched=frame[(frame.algorithm=='baseline')&(frame.strategy=='buy_hold')&(frame.cash_asset==symbol)]
                standalone=frame[(frame.algorithm=='baseline')&(frame.strategy=='fund_only')&(frame.cash_asset==symbol)]
                candidates.append(dict(cash_asset=symbol,passes=valid,delta_return=delta_return,
                    delta_sharpe=delta_sharpe,delta_max_drawdown=delta_dd,mean_stock_exposure=stock_share,
                    validation_sharpe=float(candidate.excess_sharpe.mean()),validation_return=float(candidate.total_return.mean()),
                    beats_matched_buyhold_both=bool(candidate.total_return.mean()>matched.total_return.mean()
                        and candidate.excess_sharpe.mean()>matched.excess_sharpe.mean()),
                    beats_fund_only_both=bool(candidate.total_return.mean()>standalone.total_return.mean()
                        and candidate.excess_sharpe.mean()>standalone.excess_sharpe.mean())))
            passed=sorted([x for x in candidates if x['passes']],key=lambda x:(x['validation_sharpe'],x['validation_return']),reverse=True)
            result.append(dict(algorithm=algorithm,strategy=mode,selected=passed[0]['cash_asset'] if passed else 'TMON',
                candidates=candidates,promoted=False,note='Financial-model candidate only; no learned fund selection'))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=180)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    atomic_json(args.out/'protocol.json',dict(
        hypothesis='Evaluate real accessible non-money funds for unused capital; separate from new RL learning',
        cash_assets=['TMON','TRUR','TGLD'],algorithms=['ppo','sac','td3'],strategies=['daily','periodic21'],
        training='none; previous local frozen2026 policies; TD3 daily half execution retained',
        validation=[2023,2024,2025],diagnostics=[2026],reserve_rub=1000,minimum_purchase_rub=500,
        costs='Stock0.3%, fund0% within15 executed fund orders/day; slippage5/10bps for all instruments',
        selection='VAL mean Sharpe delta>=0.03; mean return delta>=0; mean MDD delta<=2pp; '
            'mean DIRECT stock share>=50% and no more than10pp below TMON baseline. '
            'Among passing use Sharpe then return; else retain TMON. Fund-only and matched controls reported.',
        limits='Risky fund is not cash/risk-free. Frozen policy receives aggregate liquid NAV and does not '
            'learn which fund is used. First actual candle sets availability; historical API/account access '
            'not proven. No backfill or venue substitution. Known history, not independent test.',
        controls=['buy_hold','equal21','momentum63','fund_only'],
        data_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'data/funds_snapshot_20261026').glob('*') if p.is_file()},
        dividend_checks={s:sha256(ROOT/f'data/fund_distributions_20261026/{s}.json') for s in ['TRUR','TGLD']},
        fee_source='https://www.tbank.ru/invest/help/services/capital/about/how-to-invest/',
        code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'research').glob('*.py')},
        live_modified=False,independent_future_evidence=False))
    for source in (ROOT/'research').glob('*.py'):
        dest=args.out/'source/research'/source.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    base=load_panel()
    panels={s:fund_panel(base,s) for s in ['TMON','TRUR','TGLD']}
    ctx=fold(base,2026)
    deadline=time.time()+args.max_seconds
    rows=[]
    for years in ([2023,2024,2025],[2026]):
        for symbol,p in panels.items():
            for algorithm in ['ppo','sac','td3','baseline']:
                prior=Prior(algorithm) if algorithm!='baseline' else None
                controller=daily_controller(algorithm) if algorithm!='baseline' else None
                modes=['daily','periodic21'] if algorithm!='baseline' else ['buy_hold','equal21','momentum63','fund_only']
                for mode in modes:
                    multiplier=.5 if algorithm=='td3' and mode=='daily' else 1.
                    for year in years:
                        for scenario,slip in [('base',.0005),('stress',.001)]:
                            log,m=run_case(p,ctx,prior,controller,year,mode,multiplier,slip,deadline,
                                baseline=mode if algorithm=='baseline' else None,preserve_initial_funding=True,
                                account_class=ParkingAccount)
                            m.update({key:float(log[key].sum()) for key in ['fund_price_pnl_rub','fund_slippage_rub',
                                'fund_net_pnl_rub','stock_net_pnl_rub','fund_turnover_rub']})
                            if abs(m['fund_net_pnl_rub']+m['stock_net_pnl_rub']-100000*m['total_return'])>1e-6:
                                raise ValueError('Stock/fund net PnL decomposition failed')
                            rows.append(dict(algorithm=algorithm,strategy=mode,cash_asset=symbol,year=year,scenario=scenario,**m))
                            atomic_csv(log,args.out/f'{symbol}_{algorithm}_{mode}_{year}_{scenario}.csv')
                atomic_csv(pd.DataFrame(rows),args.out/'comparison.csv')
            print(symbol,years,'done',flush=True)
        if years==[2023,2024,2025]:
            atomic_json(args.out/'selection.json',choose(rows))
    atomic_json(args.out/'completed.json',dict(cases=len(rows),live_modified=False,promoted=False))


if __name__=='__main__':
    main()

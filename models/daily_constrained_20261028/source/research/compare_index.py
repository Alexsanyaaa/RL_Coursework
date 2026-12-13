"""Canonical comparison: RL policies versus one fixed IMOEX benchmark only."""
import argparse
from pathlib import Path

import pandas as pd

from .checksum import sha256
from .imoex_benchmark import DEFAULT_HISTORY, load_history, year_result
from .io import atomic_csv, atomic_json
from .panel import load_panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents',type=Path,required=True,help='Existing frozen-agent comparison CSV')
    parser.add_argument('--index-data',type=Path,default=DEFAULT_HISTORY)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    data=pd.read_csv(args.agents)
    agents=data[data.algorithm.isin(['ppo','sac','td3'])&data.strategy.isin(['daily','periodic21'])].copy()
    agents=agents[agents.year.isin([2023,2024,2025,2026])]
    if agents.duplicated(['algorithm','strategy','cash_asset','year','scenario']).any():
        raise ValueError('Ambiguous agent variants; provide one locked policy per configuration')
    panel=load_panel()
    history=load_history(args.index_data)
    index=[]
    for year in [2023,2024,2025,2026]:
        log,m=year_result(panel,year,history)
        atomic_csv(log,args.out/f'IMOEX_{year}.csv')
        index.append(dict(algorithm='benchmark',strategy='buy_hold_IMOEX',cash_asset='none',scenario='fixed_reference',**m))
    baseline=pd.DataFrame(index)
    atomic_csv(baseline,args.out/'index_yearly.csv')
    atomic_csv(pd.concat([agents,baseline],ignore_index=True),args.out/'comparison.csv')
    summary=agents.groupby(['algorithm','strategy','cash_asset','scenario'],sort=False).agg(
        years=('year','nunique'),mean_return=('total_return','mean'),mean_sharpe=('excess_sharpe','mean'),
        mean_annual_mdd=('max_drawdown','mean'),worst_annual_mdd=('max_drawdown','max')).reset_index()
    if (summary.years!=4).any():
        raise ValueError('Need all four comparable annual periods')
    reference=dict(algorithm='benchmark',strategy='buy_hold_IMOEX',cash_asset='none',scenario='fixed_reference',years=4,
        mean_return=float(baseline.total_return.mean()),mean_sharpe=float(baseline.excess_sharpe.mean()),
        mean_annual_mdd=float(baseline.max_drawdown.mean()),worst_annual_mdd=float(baseline.max_drawdown.max()))
    summary=pd.concat([summary,pd.DataFrame([reference])],ignore_index=True)
    summary['delta_mean_return_vs_index']=summary.mean_return-reference['mean_return']
    summary['delta_mean_sharpe_vs_index']=summary.mean_sharpe-reference['mean_sharpe']
    summary['delta_mean_annual_mdd_vs_index']=summary.mean_annual_mdd-reference['mean_annual_mdd']
    atomic_csv(summary,args.out/'mean_2023_2026.csv')
    atomic_json(args.out/'protocol.json',dict(benchmark='IMOEX price index ONLY, fixed for every agent and fund scenario',
        source_agent_csv_sha256=sha256(args.agents),source_index_sha256=sha256(args.index_data/'IMOEX.csv'),
        annual_reset=100000,years=[2023,2024,2025,2026],last_date='2026-10-20',
        normalization='100000*official_index_close/current_year_previous_last_panel_session_index_close',
        risk_free='Same historical key rate, previous observation, calendar day accrual; Sharpe log returns sqrt252',
        missing_index_session='Past last observed close only; zero index movement when index closed; no claimed trades',
        benchmark_costs='Theoretical price-index reference, no funds, trading fees, spread or added dividends',
        limits='IMOEX excludes dividends; agent accounts include pretax dividends. This difference is explicit. '
            '2023-2025 validation,2026 already examined. No independent test claim.',
        legacy_stock_basket_baselines_excluded=True,live_modified=False))
    print(baseline[['year','total_return','excess_sharpe','max_drawdown']].to_string(index=False))
    print('MEAN',reference)


if __name__=='__main__':
    main()

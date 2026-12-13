"""Загрузка панели и причинных признаков для расширяемой корзины.

Все признаки даты t считаются только по данным, известным к закрытию t.
Решение исполняется на открытии t+1. Признаки акций — кросс-секционные ранги
среди доступных в этот день бумаг, поэтому сеть не привязана к конкретному
тикеру и к их числу: новые бумаги оцениваются по тем же правилам.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..checksum import sha256

ROOT = Path(__file__).resolve().parents[2]
STOCK_FEATURES = ('ret5', 'ret21', 'ret63', 'mom12_1', 'vol63', 'liquidity', 'from_high252', 'div_yield12m')
MARKET_FEATURES = ('imoex_r5', 'imoex_r21', 'imoex_r63', 'imoex_vol21', 'breadth21', 'dispersion21',
                   'rate', 'rate_change63', 'rate_is_key', 'usd_r21', 'brent_r21', 'gold_r21', 'gold_r63')
F = len(STOCK_FEATURES)
M = len(MARKET_FEATURES)


@dataclass
class Market:
    dates: np.ndarray
    tickers: tuple
    opens: np.ndarray
    closes: np.ndarray
    traded: np.ndarray
    listed: np.ndarray
    liquidity: np.ndarray
    last: np.ndarray
    lots: np.ndarray
    lot_known: np.ndarray
    issuer: np.ndarray
    dividends: dict            # ex_index -> [(col, amount, pay_date)]
    rate: np.ndarray
    rate_kind: np.ndarray
    raw_market: np.ndarray     # [T, M] до нормализации
    ranks: np.ndarray = None   # [T, N, F] кросс-секционные ранги [-1, 1]
    eligible: np.ndarray = None
    bench: np.ndarray = None   # лог-доходность равновзвешенной доступной корзины (закрытие t-1 -> t)
    info: dict = field(default_factory=dict)

    @property
    def T(self): return len(self.dates)

    @property
    def N(self): return len(self.tickers)

    def year_bounds(self, year):
        years = pd.DatetimeIndex(self.dates).year
        idx = np.flatnonzero(years == year)
        if not len(idx) or idx[0] == 0:
            raise ValueError(f'Нет полного года {year}')
        return int(idx[0]-1), int(idx[-1])


def _verify(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name, digest in manifest['files'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Изменён файл панели {name}')
    return manifest


def _aligned(series, dates, lag_days):
    """Значение, опубликованное не позже даты минус задержка публикации."""
    s = series.sort_index()
    target = pd.DatetimeIndex(dates) - pd.Timedelta(days=lag_days)
    pos = np.searchsorted(s.index.values, target.values, side='right')-1
    out = np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan)
    return pd.Series(out).ffill().bfill().to_numpy()


def load(panel_dir, rates_dir=ROOT/'data/policy_rates_20261027_v2', macro=ROOT/'data/macro_snapshot_20261027/levels.csv',
         index_csv=ROOT/'data/imoex_history_20261027/IMOEX.csv', top_k=50, min_history=63, min_turnover=1e6, end=None,
         gold_fund=ROOT/'data/funds_snapshot_20261026/TGLD.csv', gold_fee=.012, universe=None, exclude=(), include=()):
    folder = Path(panel_dir)
    manifest = _verify(folder)
    with np.load(folder/'panel.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    T = len(a['dates'])
    if end is not None:
        T = int(np.searchsorted(a['dates'], np.datetime64(end), side='right'))
        a = {k: (v[:T] if v.ndim and v.shape[0] == len(a['dates']) and k not in ('tickers', 'lots', 'lot_known', 'issuer', 'first', 'last', 'delisted') else v) for k, v in a.items()}
        a['last'] = np.minimum(a['last'], T-1)
    divs = {}
    for e in json.loads((folder/'dividends.json').read_text(encoding='utf8')):
        if e['ex_index'] < T:
            divs.setdefault(e['ex_index'], []).append((e['col'], e['amount'], np.datetime64(e['pay'], 'D')))
    dates = a['dates']
    # Ставки ЦБ: рефинансирования до 13.09.2013, ключевая после.
    rates = pd.read_csv(Path(rates_dir)/'daily.csv', parse_dates=['date']).set_index('date')
    pos = np.searchsorted(rates.index.values, dates.astype('datetime64[ns]'), side='right')-1
    if (pos < 0).any():
        raise ValueError('Ставка ЦБ не покрывает начало панели')
    rate = rates.rate.to_numpy()[pos]; kind = (rates.rate_kind.to_numpy()[pos] == 'key').astype(float)
    if pd.Timestamp(dates[-1]) > rates.index.max():
        raise ValueError('Ставка ЦБ не покрывает конец панели: обновите data/policy_rates_*')
    m = Market(dates=dates, tickers=tuple(a['tickers'].tolist()), opens=a['opens'], closes=a['closes'],
               traded=a['traded'], listed=a['listed'], liquidity=a['liquidity'], last=a['last'], lots=a['lots'],
               lot_known=a['lot_known'], issuer=a['issuer'], dividends=divs, rate=rate, rate_kind=kind,
               raw_market=None, info=dict(panel_manifest_sha256=sha256(folder/'manifest.json'), panel=str(folder),
                                           top_k=top_k, min_history=min_history, min_turnover=min_turnover))
    _stock_features(m, top_k, min_history, min_turnover, universe, exclude, include)
    _market_features(m, macro, index_csv)
    _add_gold(m, macro, gold_fund, gold_fee)
    return m


GOLD = 'TGLD@'


def _add_gold(m, macro, fund_csv, fee):
    """Золотой фонд TGLD как отдельный инструмент (комиссия 0, лот 1).

    С 25.08.2021 — фактические свечи TGLD. До этого — учётная цена золота ЦБ в рублях за грамм,
    уменьшенная на 1,2% в год (фактическое расхождение TGLD с ценой ЦБ за 2021–2026) и
    пристыкованная к первой цене фонда. Это приближение доступности золота в обучающие годы,
    а не реальная история фонда; в отчёте период приближения помечен.
    """
    dates = pd.DatetimeIndex(m.dates)
    lv = pd.read_csv(macro, parse_dates=['source_date'])
    gold = lv[lv.series == 'gold_rub_gram'].set_index('source_date').value.sort_index()
    proxy = _aligned(gold, dates, 0)
    years = (dates-dates[0]).days.to_numpy()/365.25
    proxy = proxy*np.exp(-fee*years)
    close = proxy.copy(); open_ = np.r_[proxy[0], proxy[:-1]]
    real_from = None
    if fund_csv and Path(fund_csv).exists():
        f = pd.read_csv(fund_csv, parse_dates=['date']).set_index('date')
        f = f[f.close > 0]
        idx = dates.get_indexer(f.index)
        ok = idx >= 0
        if ok.any():
            first = int(idx[ok].min())
            scale = f.close.iloc[np.flatnonzero(ok)[0]]/proxy[first]
            close[:first] *= scale; open_[:first] *= scale
            real = pd.DataFrame(index=dates[first:]).join(f[['open', 'close']])
            real = real.ffill()
            close[first:] = real.close.to_numpy(); open_[first:] = real.open.fillna(real.close).to_numpy()
            real_from = str(dates[first].date())
    T = m.T
    def col(a, v): return np.concatenate([a, np.asarray(v).reshape(T, 1).astype(a.dtype)], 1)
    m.opens, m.closes = col(m.opens, open_), col(m.closes, close)
    m.traded, m.listed = col(m.traded, np.ones(T, bool)), col(m.listed, np.ones(T, bool))
    m.eligible = col(m.eligible, np.zeros(T, bool))
    m.liquidity = col(m.liquidity, np.zeros(T))
    m.ranks = np.concatenate([m.ranks, np.zeros((T, 1, F), np.float32)], 1)
    m.last = np.r_[m.last, T-1]; m.lots = np.r_[m.lots, 1.]; m.lot_known = np.r_[m.lot_known, True]
    m.issuer = np.r_[m.issuer, m.issuer.max()+1].astype(m.issuer.dtype)
    m.tickers = tuple(m.tickers)+(GOLD,)
    m.fund = np.r_[np.zeros(len(m.lots)-1, bool), True]
    m.gold = len(m.lots)-1
    m.info['gold'] = dict(real_from=real_from, before='ЦБ золото руб/г минус 1,2% в год, пристыковано к TGLD', fee=fee)


LEGACY12 = ('GAZP', 'LKOH', 'MOEX', 'MTSS', 'RTKM', 'RTKMP', 'SBER', 'SBERP', 'SNGS', 'SNGSP', 'TATN', 'TATNP')


def _stock_features(m, top_k, min_history, min_turnover, universe=None, exclude=(), include=()):
    T, N = m.T, m.N
    close = m.closes
    div = np.zeros((T, N))
    for k, items in m.dividends.items():
        for j, amount, _ in items:
            div[k, j] += amount
    prev = np.vstack([close[:1], close[:-1]])
    r = np.where(m.traded, np.log((close+div)/prev), 0.)
    r[0] = 0.; r = np.where(np.isfinite(r), r, 0.)
    L = np.cumsum(r, 0)
    def lagdiff(h):
        out = np.zeros_like(L); out[h:] = L[h:]-L[:-h]; return out
    seen = np.cumsum(m.traded, 0)
    vol = pd.DataFrame(np.where(m.listed, r, np.nan)).rolling(63, min_periods=20).std().to_numpy()*np.sqrt(252)
    high = pd.DataFrame(np.where(m.listed, close, np.nan)).rolling(252, min_periods=1).max().to_numpy()
    divsum = pd.DataFrame(div).rolling(252, min_periods=1).sum().to_numpy()
    mom = np.zeros_like(L); mom[252:] = L[231:-21]-L[:-252]
    raw = np.stack([lagdiff(5), lagdiff(21), lagdiff(63), mom, np.nan_to_num(vol, nan=0.3),
                    np.log1p(m.liquidity), np.log(close/high), divsum/close], -1)
    # Нет достаточной истории — признак нейтрален (ранг 0), а не выдуман.
    raw[..., 3] = np.where(seen >= 252, raw[..., 3], np.nan)
    raw[..., 2] = np.where(seen >= 63, raw[..., 2], np.nan)
    eligible = m.listed & m.traded & (seen >= min_history) & (m.liquidity >= min_turnover)
    if universe is not None:
        # Фиксированный список (например, прежние 12 бумаг) — для сопоставления с прежними моделями.
        eligible &= np.isin(np.array(m.tickers), list(universe))[None, :]
    if exclude:
        # Исключение по решению пользователя (например, бумаги, на которых без шорта нечего делать).
        eligible &= ~np.isin(np.array(m.tickers), list(exclude))[None, :]
    rank_liq = np.where(eligible, -m.liquidity, np.inf).argsort(1).argsort(1)
    base = eligible.copy()
    eligible &= rank_liq < top_k
    if include:
        # Всегда доступны к покупке (если по ним идут торги и есть история) — сверх топа ликвидности.
        # Покупать ли их, решает агент.
        eligible |= base & np.isin(np.array(m.tickers), list(include))[None, :]
    ranks = np.zeros((T, N, F), np.float32)
    for t in range(T):
        ids = np.flatnonzero(eligible[t])
        if len(ids) < 2:
            continue
        x = pd.DataFrame(raw[t, ids])
        rk = x.rank(axis=0, method='average').to_numpy()
        cnt = x.notna().sum(axis=0).to_numpy()
        ranks[t, ids] = np.nan_to_num(2*(rk-1)/np.maximum(cnt-1, 1)-1, nan=0.)
    m.ranks, m.eligible = ranks, eligible
    # Ориентир награды: равновзвешенная доступная вчера корзина, полная доходность.
    simple = np.expm1(r)
    avail = np.zeros_like(eligible); avail[1:] = eligible[:-1]
    m.bench = np.log1p(np.where(avail, simple, 0.).sum(1)/np.maximum(avail.sum(1), 1))
    m.bench[avail.sum(1) == 0] = 0.
    m.stock_log_return = r
    m.raw_stock = raw


def _market_features(m, macro, index_csv):
    dates = pd.DatetimeIndex(m.dates)
    idx = pd.read_csv(index_csv, parse_dates=['TRADEDATE']).set_index('TRADEDATE').CLOSE
    imoex = np.log(_aligned(idx, dates, 0))
    def d(x, h):
        out = np.zeros_like(x); out[h:] = x[h:]-x[:-h]; return out
    ir = d(imoex, 1)
    vol = pd.Series(ir).rolling(21, min_periods=5).std().fillna(0.).to_numpy()*np.sqrt(252)
    r21 = m.raw_stock[..., 1]
    breadth = np.where(m.eligible, r21 > 0, False).sum(1)/np.maximum(m.eligible.sum(1), 1)
    disp = pd.DataFrame(np.where(m.eligible, r21, np.nan)).std(axis=1).fillna(0.).to_numpy()
    rate_change = np.zeros(m.T); h = 63
    rate_change[h:] = np.where(m.rate_kind[h:] == m.rate_kind[:-h], m.rate[h:]-m.rate[:-h], 0.)
    lv = pd.read_csv(macro, parse_dates=['source_date'])
    series = {s: g.set_index('source_date').value for s, g in lv.groupby('series')}
    usd = np.log(_aligned(series['usd_rub'], dates, 1))
    brent = np.log(_aligned(series['brent_usd'], dates, 7))
    gold = np.log(_aligned(series['gold_rub_gram'], dates, 1))
    m.raw_market = np.stack([d(imoex, 5), d(imoex, 21), d(imoex, 63), vol, breadth, disp, m.rate, rate_change,
                             m.rate_kind, d(usd, 21), d(brent, 21), d(gold, 21), d(gold, 63)], -1).astype(float)
    m.imoex_log = imoex


@dataclass
class Scale:
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, x):
        return np.clip((x-self.mean)/self.std, -5, 5)

    def as_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist())


def fit_scale(m, start, end):
    x = m.raw_market[start:end+1]
    std = np.maximum(x.std(0), 1e-3)
    std[MARKET_FEATURES.index('rate_is_key')] = 1.
    mean = x.mean(0); mean[MARKET_FEATURES.index('rate_is_key')] = 0.
    return Scale(mean, std)

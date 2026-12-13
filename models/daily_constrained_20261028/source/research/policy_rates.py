"""Dated CBR refinancing/key-rate snapshot, isolated from frozen research data."""
import argparse
from datetime import date
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import ssl
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .checksum import sha256
from .io import atomic_csv, atomic_json
from .panel import ROOT

REF_URL = 'https://www.cbr.ru/statistics/idkp_br/refinancing_rates1/'
KEY_URL = 'https://www.cbr.ru/hd_base/KeyRate/'
INTRO_URL = 'https://www.cbr.ru/press/pr/?file=130913_1350427l.htm'
SWITCH = pd.Timestamp('2013-09-13')


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows = []; self.row = []; self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.row = []
        elif tag in ('td', 'th'): self.cell = []

    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(' '.join(' '.join(self.cell).split())); self.cell = None
        elif tag == 'tr' and self.row: self.rows.append(self.row)


def table_rows(html):
    parser = TableRows(); parser.feed(html); return parser.rows


def refinancing_rows(html):
    months = dict(zip(('янв','фев','мар','апр','мая','июн','июл','авг','сен','окт','ноя','дек'), range(1,13)))
    result = []
    for row in table_rows(html):
        if len(row) < 2 or not re.fullmatch(r'\d+(?:[,.]\d+)?', row[1]): continue
        match = re.search(r'(\d{1,2})\s+([а-я]+)\s+(\d{4})', row[0].lower())
        if not match: continue
        day, month, year = match.groups()
        when = date(int(year), months[month[:3]], int(day)).isoformat()
        result.append(dict(date=when, rate=float(row[1].replace(',','.'))/100,
                           rate_kind='refinancing', source=REF_URL))
    if not result: raise ValueError('CBR refinancing table format changed')
    return result


def key_rows(html):
    result = []
    for row in table_rows(html):
        if len(row) < 2 or not re.fullmatch(r'\d{2}\.\d{2}\.\d{4}', row[0]): continue
        if not re.fullmatch(r'\d+(?:[,.]\d+)?', row[1]): continue
        result.append(dict(date=pd.to_datetime(row[0],dayfirst=True).date().isoformat(),
            rate=float(row[1].replace(',','.'))/100, rate_kind='key', source=KEY_URL))
    if not result: raise ValueError('CBR key-rate table format changed')
    return result


def compose(ref, key, start, end):
    ref = pd.DataFrame(ref); key = pd.DataFrame(key)
    for frame in (ref,key): frame['date'] = pd.to_datetime(frame.date)
    # Public introduction announcement fills Sep13--16, absent from KeyRate table.
    initial = pd.DataFrame([dict(date=SWITCH,rate=.055,rate_kind='key',source=INTRO_URL)])
    observations = pd.concat([ref[ref.date < SWITCH],initial,key[key.date > SWITCH]],ignore_index=True)
    if observations.date.duplicated().any(): raise ValueError('Ambiguous dated rates')
    observations = observations.sort_values('date')
    dates = pd.date_range(start,end,freq='D')
    aligned = observations.set_index('date').reindex(dates,method='ffill')
    if aligned.rate.isna().any() or (aligned.rate <= 0).any():
        raise ValueError('Missing past policy rate; future backfill is forbidden')
    source_dates = observations.set_index('date').assign(source_date=observations.date.to_numpy())
    aligned['source_date'] = source_dates.source_date.reindex(dates,method='ffill').to_numpy()
    aligned.index.name = 'date'
    aligned = aligned.reset_index()
    for name in ('date','source_date'): aligned[name] = aligned[name].dt.strftime('%Y-%m-%d')
    return observations.assign(date=observations.date.dt.strftime('%Y-%m-%d')), aligned


def prepare(out, start='2006-01-01', end='2026-10-20'):
    out = Path(out); out.mkdir(parents=True,exist_ok=False)
    context = ssl.create_default_context()
    cert = ROOT/'server_snapshot/live/certs/russian_trusted_root_ca_pem.crt'
    if cert.is_file(): context.load_verify_locations(str(cert))
    urls = dict(refinancing=REF_URL, introduction=INTRO_URL, key=KEY_URL+'?'+urllib.parse.urlencode({
        'UniDbQuery.Posted':'True','UniDbQuery.From':'13.09.2013',
        'UniDbQuery.To':pd.Timestamp(end).strftime('%d.%m.%Y')}))
    pages = {}
    for name,url in urls.items():
        with urllib.request.urlopen(url,context=context,timeout=30) as response: raw = response.read()
        (out/f'{name}.html').write_bytes(raw); pages[name] = raw.decode('utf-8-sig')
    if not ('5,50' in pages['introduction'] and '2013' in pages['introduction']):
        raise ValueError('Cannot verify initial key-rate announcement')
    observations, daily = compose(refinancing_rows(pages['refinancing']),key_rows(pages['key']),start,end)
    atomic_csv(observations,out/'observations.csv'); atomic_csv(daily,out/'daily.csv')
    atomic_json(out/'manifest.json',dict(start=start,end=end,rows=len(daily),sources=urls,
        files={p.name:sha256(p) for p in out.iterdir() if p.is_file()},
        switch='2013-09-13',unit='annual fraction',
        definition='Refinancing before switch, key rate thereafter; historical policy proxy, not investment return',
        feature_change='20 trading-session change is zero across source boundary; rate_kind is separate input',
        server_contacted=False))
    return daily


def apply_rates(panel, folder, enabled=True):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name,digest in manifest['files'].items():
        if Path(name).name != name or sha256(folder/name) != digest: raise ValueError('Changed rate snapshot')
    frame = pd.read_csv(folder/'daily.csv')
    frame['date'] = pd.to_datetime(frame.date)
    aligned = frame.set_index('date').reindex(pd.DatetimeIndex(panel.dates),method='ffill')
    if aligned.rate.isna().any() or pd.Timestamp(panel.dates[-1]) > pd.Timestamp(manifest['end']):
        raise ValueError('Rate snapshot does not cover panel')
    panel.rate = aligned.rate.to_numpy(float)
    kind = (aligned.rate_kind == 'key').to_numpy(float)
    change = np.zeros(len(kind))
    change[20:] = np.where(kind[20:] == kind[:-20],5*(panel.rate[20:]-panel.rate[:-20]),0.)
    panel.market_features = panel.market_features.copy()
    panel.market_features[:,5] = panel.rate if enabled else 0.
    panel.market_features[:,6] = change if enabled else 0.
    panel.rate_kind = kind if enabled else np.zeros(len(kind))
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--start',default='2006-01-01'); parser.add_argument('--end',default='2026-10-20')
    args = parser.parse_args()
    result = prepare(args.out,args.start,args.end)
    print(f'Prepared {len(result)} calendar dates in {args.out}')


if __name__ == '__main__': main()

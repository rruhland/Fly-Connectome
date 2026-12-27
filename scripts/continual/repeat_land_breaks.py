"""CL1813. Post-hoc, descriptive split of the first uncredited contact."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .repeat_land_score import ROOT, pair, src, study


def classify(row):
    j = 1+row['n']
    if j>=len(row['contacts']):
        return 'absent'
    c = row['contacts'][j]
    if row['expiry'] is not None and c['time']>=row['expiry']/30.:
        return 'expired'
    slow = c['speed']<=.05
    short = c['rise']<.045
    if slow and short:
        return 'both'
    if slow:
        return 'speed'
    if short:
        return 'rise'
    raise ValueError(c)


def summarize(rows):
    data = {}
    for k in study.MODES:
        subset = [r[k] for r in rows]
        entries = Counter(map(classify,subset))
        for j in (1,2,3):
            attempts = [r['contacts'][j] for r in subset if r['n']>=j-1 and len(r['contacts'])>j
                        and (r['expiry'] is None or r['contacts'][j]['time']<r['expiry']/30.)]
            entries[f'contact{j}'] = dict(count=len(attempts),
                 median=[float(np.median([c[v]*1000 for c in attempts])) for v in
                         ('speed','rise','radius')] if attempts else [])
        data[k] = dict(entries)
    return data


def main():
    paths = [ROOT/f'check-{k}.json.gz' for k in range(8)]
    rows = [r for p in paths for r in pair.read(p)['rows']]
    out = dict(pins=src.pins(paths+[Path(__file__)]),cpu=pair.cpu(),
               weak=summarize([r for r in rows if r['level']<.7]),
               lively=summarize([r for r in rows if r['level']>.7]))
    with (ROOT/'breaks.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

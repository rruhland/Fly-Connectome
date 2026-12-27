"""CL1774. Summarize first attempts including failures and stopping movement."""
import json
from pathlib import Path

import numpy as np

from . import landing_play_score as verify
from .landing_play_score import study,MODES,pair,ROOT,src,check


def totals(rows):
    data = check.report(rows,MODES)
    prior = np.array([r['prior']['hits'] for r in rows])
    for k,s in data.items():
        n = np.array([r[k]['hits'] for r in rows])
        v = n-prior
        s.update(floor=int(sum(r[k]['floor'] for r in rows)),
                 strong=int(sum(r[k]['strong'] for r in rows)),
                 gained=int(v.clip(min=0).sum()),lost=int((-v).clip(min=0).sum()),
                 displaced=int(((n==0)&(prior>0)).sum()),
                 omit_best=int(v.sum()-v.max()),median=float(np.median(n)))
    return data


def main():
    paths = [ROOT/f'check-{j}.json.gz' for j in range(0,28,4)]
    data = [pair.read(p) for p in paths]
    rows = [r for d in data for r in d['rows']]
    assert [r['seed'] for r in rows]==list(range(study.FIRST,study.FIRST+28))
    assert all(r['level'] for r in rows[:24]) and all(r['level'] is None for r in rows[24:])
    rows = rows[:24]
    stats = {}
    for group,batch in [('all',rows),('weak',[r for r in rows if r['level']<.7]),
                        ('lively',[r for r in rows if r['level']>.7])]:
        stats[group]=dict(n=len(batch),actors=totals(batch))
    files = [*paths,Path(__file__),Path(verify.__file__),Path(check.__file__)]
    output = dict(stats=stats,cpu=sum(d['cpu'] for d in data)+pair.cpu(),pins=src.pins(files))
    with (ROOT/'results.json').open('x') as f:
        json.dump(output,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

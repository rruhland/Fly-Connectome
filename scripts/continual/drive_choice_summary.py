"""CL1765. Keep the complete first-attempt statistics and surface speed differences."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import drive_choice_score as test
from .drive_choice_score import ROOT, ACTORS, check, src, trial


def totals(rows):
    data = check.report(rows, ACTORS)
    for k in ACTORS:
        s = data[k]
        s['floor'] = int(sum(r[k]['floor'] for r in rows))
        s['strong'] = int(sum(r[k]['strong'] for r in rows))
        n = np.array([r[k]['hits'] for r in rows])
        y = np.array([r['select']['hits'] for r in rows])
        s['vs_selected'] = dict(gains=int((y-n).clip(min=0).sum()),losses=int((n-y).clip(min=0).sum()),
                                lost_openings=int(((n>0)&(y==0)).sum()),
                                omit_best=int((y-n).sum()-(y-n).max()))
        s['median'] = float(np.median(n))
    return data


def main():
    paths = [ROOT/f'check-{j}.json.gz' for j in range(0,28,4)]
    data = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    rows = [r for d in data for r in d['rows']]
    assert [r['seed'] for r in rows] == list(range(trial.FIRST,trial.FIRST+28))
    assert all(r['level'] for r in rows[:24]) and all(r['level'] is None for r in rows[24:])
    stats = {}
    for name,group in [('all',rows[:24]), ('selected',[r for r in rows[:24] if r['fast']]),
                       ('unchanged',[r for r in rows[:24] if not r['fast']])]:
        stats[name] = dict(n=len(group),actors=totals(group))
    files = [*paths,Path(__file__),Path(test.__file__),Path(check.__file__)]
    output = dict(stats=stats,cpu=sum(d['cpu'] for d in data)+trial.base.gap.job.base.cpu(),
                  pins=src.pins(files))
    with (ROOT/'results.json').open('x') as f:
        json.dump(output,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

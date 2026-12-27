"""CL1656. Count all witnesses compatible with each actual tape prefix."""
import gzip
import json
from pathlib import Path
import numpy as np

from .delayed_reach import ROOT, cpu_time, pins


def changed(r, arm):
    return next((i for i, x in enumerate(arm['pitch'], arm['cut'])
                 if x != r['tape'][i][1:4]), r['stop'])


def best(r, at):
    options = [a for a in r['branches'] if changed(r, a) >= at]
    return max([r['actual'], *options], key=lambda x: x['n'])


def main():
    source = ROOT/'results.json.gz'
    rows = json.loads(gzip.decompress(source.read_bytes()))['rows']
    detail = []
    for r in rows:
        if 'two+0' not in r['cuts']:
            continue
        old = r['actual']
        event = old['contacts'][2] if len(old['contacts']) >= 3 else old['miss']
        after = best(r, r['cuts']['two+0'])
        detail.append(dict(seed=r['seed'], e=r['e'], old=old['n'], renewalLag=(1+r['cuts']['renewal'])/30-event['time'],
                           n={k: best(r, t)['n'] for k, t in r['cuts'].items()},
                           after=(1+changed(r, after))/30 if after['n'] > old['n'] else None,
                           changes=[changed(r, a) for a in r['branches']]))
    assert len(detail) == 21 and min(d['renewalLag'] for d in detail) > 0
    summary = {}
    for e in (.62, .78):
        sub = [d for d in detail if d['e'] == e]
        summary[e] = {k: [sum(d['n'][k] >= j for d in sub) for j in range(1, 5)] for k in sub[0]['n']}
    with (ROOT/'summary.json').open('x') as f:
        json.dump(dict(rows=detail, summary=summary, pins=pins([source, Path(__file__)]), cpu=cpu_time()), f)
        f.write('\n')


if __name__ == '__main__':
    main()

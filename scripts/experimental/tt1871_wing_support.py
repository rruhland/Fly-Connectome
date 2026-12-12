"""Support of rapid approaches in TT905's earned public memories."""
import numpy as np
from pathlib import Path
from . import tt1870_lag_memory as M, tt1781_depth_cue as Q
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1871_wing_support')


def distances(target,bank,exclude=None):
    errors = [np.max(abs(col-value)/scale,axis=1)
              for value,col,scale in zip(target,bank,[1.,[.16,.07,.10,.15,.18],.10,.035],strict=True)]
    gap = np.maximum.accumulate(errors,axis=0)
    if exclude is not None:
        gap[:,exclude] = np.inf
    return gap.min(axis=1).tolist()


def grade(rows):
    ds = np.array([r['gap'] for r in rows])
    return dict(n=len(rows),supported=(ds<=1.).sum(0).tolist(),
                median=np.median(ds,axis=0).tolist())


def run():
    p = _read(M.PLAN)
    assert p['bank']==_hash(M.BANK)
    q = _read(Q.PLAN)
    assert all(_hash(Path(k))==v for k,v in q['pins'].items())
    with np.load(M.BANK) as data:
        bank = [data[k] for k in ('key','q','lag','velocity')]
        within = [dict(gap=distances([k[i] for k in bank],bank,i))
                  for i in np.flatnonzero(data['wing'])]
    cases = {}
    for panel,i,f in q['sources']:
        for pt in _read(Path(f))['points']:
            for r in M.B.point_rows(pt,i,str(panel)):
                if not r['leg'] or r['prefix'] in cases:
                    continue
                t = pt['windows'][r['leg']]['ticks']
                cases[r['prefix']] = dict(prefix=r['prefix'],paid=r['paid'],panel=panel,
                    wing=r['family']!='other',gap=distances(M.key(t[:7]),bank))
    rows = list(cases.values())
    wings = [r for r in rows if r['wing']]
    stats = dict(within=grade(within),all=grade(rows),other=grade([r for r in rows if not r['wing']]),
                 wings=grade(wings),won=grade([r for r in wings if r['paid']]),
                 lost=grade([r for r in wings if not r['paid']]))
    ROOT.mkdir(exist_ok=True)
    files = [Path(__file__),Path(M.__file__),M.PLAN,Q.PLAN]
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Descriptive TT905 win coverage, progressively requiring optical flight, posture, '
        'tracking lag and encoder velocity at +6. Every axis must be within tolerance on a '
        'single remembered stroke. Within uses TT905 wings excluding that packet only. '
        'Compare nine TT1781 historical panels. No policy change or causal claim.',
        stats=stats,rows=rows))
    print(stats)


if __name__=='__main__':
    run()

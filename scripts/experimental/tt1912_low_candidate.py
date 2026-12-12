"""Exploratory selection after inspecting all TT1910 and TT1911 trials."""
from pathlib import Path
import sys
if __name__ == '__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1911_early_arc as E
from .tt4_transfer_trial import _read,_write,_hash

A = E.A
ROOT = Path('artifacts/tt1912_low_candidate')
SELECTED = 102


def eligible(flight):
    return .18 <= abs(flight[0]) <= .32 and flight[1] < 1.


def direct(x, ref, limits, coef):
    """At ordinary onset on an earned shot. None keeps the original controller."""
    if x is None or not eligible(A.L.V.flight(x)):
        return None
    return A.arc(x, ref, limits, coef, A.programs()[SELECTED-1])[0]


def report():
    s = _read(E.ROOT/'summary.json')
    with np.load(A.ROOT/'effects.npz') as d:
        y = d['legal']
        active = np.array([eligible(A.L.V.flight(x)) for x in d['x']])
        base = y[:,0]
        new = np.where(active,y[:,SELECTED],base)
    assert SELECTED in E.PICKS
    rows = s['rows']
    assert not any(r['paid'] for r in rows)
    eligible_rows = [r for r in rows if eligible(r['onset']['flight'])]
    return dict(rule='After reviewing both archives, use #102 on earned arrivals at '
        'ordinary onset with projected width .18 to .32 m and height below 1 m. '
        'Isolated practice only. No independent test or claim about live play.',
        original=dict(active=int(active.sum()),prior=int(base.sum()),new=int(new.sum()),
                      lost=int((base&~new).sum())),
        tt1823=dict(active=len(eligible_rows),prior=0,
            saved=[r['launch'] for r in eligible_rows if SELECTED in r['onset']['legal']],
            coverage={k:sum(bool(r[k]['legal']) for r in rows) for k in ['onset','early']}))


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    files=[Path(__file__),A.ROOT/'effects.npz',A.ROOT/'summary.json',
           E.ROOT/'protocol.json',E.ROOT/'summary.json']
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
        for f in files},results=report()))

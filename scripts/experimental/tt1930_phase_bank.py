"""Aligned movement memory from public TT905 and TT1155 awards."""
from pathlib import Path
import sys

import numpy as np

from . import tt1155_practice_archive as A, tt1453_motion_prior as M
from . import tt1730_approach_history as V, tt1741_servo_practice as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1930_phase_bank')
BANK = ROOT/'path.npz'
CENTER = _read(M.PLAN)['center']
GRID = np.arange(1,19)/10


def key(ticks):
    t = ticks[6]
    s = M.side(ticks[0]['x'])
    x = V.flight(t['x'])
    x[[0,3]] *= -s
    q,last,ref = M.fold([t['q'],ticks[5]['q'],t['ref']],s,CENTER)
    return np.r_[x/[.065,.065,.045,1.5,.95,1.2], q/[.44,.25,.3,.5,.5],
                 (q-last)/.085, (ref-q)/.22], s, np.clip(60*x[2],4.,22.)


def warp(values,times):
    return np.stack([np.interp(times,np.arange(len(values)),v) for v in values.T],axis=1)


def sources(paths):
    parent = ROOT.parent/'tt905_confirmation'
    audit = parent/'audit-carry.json'
    paths.append(audit)
    for i,h in enumerate(_read(audit)['result']['files']):
        f = parent/f'carry-{i:02}.json.gz'
        paths.append(f)
        assert _hash(f)==h
        yield from _read(f)['points']
    paths.append(A.SUMMARY)
    archive = _read(A.SUMMARY)
    for f in sorted(set(p['source'] for p in archive['points'])):
        paths.append(Path(f))
        assert _hash(Path(f))==archive['pins'][f]
        d = _read(Path(f))
        yield from d.get('points',[d.get('point')])


def build():
    ROOT.mkdir(exist_ok=True)
    target = S.ROOT/'summary.json'
    ref = _read(target)['rows']
    ids = {r['launch'] for r in ref}
    releases = {r['release'] for r in ref}
    paths = [Path(__file__),Path(A.__file__),Path(M.__file__),Path(V.__file__),target,M.PLAN]
    rows, seen = [],set()
    for pt in sources(paths):
        i,h = pt['card']['id'],A.finger(pt['shot'])
        if i in ids or h in releases or h in seen:
            continue
        seen.add(h)
        for w,c in zip(pt['windows'],pt['credit'],strict=True):
            t = w['ticks']
            if not c['legal'] or len(t)<12 or not t[0]['x'] or not t[6]['x'] or t[6]['x'][4]>=-.85:
                continue
            k,s,eta = key(t[:7])
            path = M.fold([v['ref'] for v in t[6:]],s,CENTER)
            rows.append((k,warp(path,eta*GRID),i,h))
    np.savez_compressed(BANK,**dict(zip(('key','path','launch','release'),map(np.array,zip(*rows)))))
    _write(ROOT/'summary.json',dict(pins=A.pins(paths),bank=_hash(BANK),n=len(rows),
        method='One instance per launch fingerprint, excluding TT1741 launches and releases. '
        'Normalize successful public reference histories by time to a fixed plane at +6, '
        'reflect pan and roll onto the same wing. Keep both first replies and follow-ups.'))
    print(len(rows))


if __name__=='__main__':
    sys.setrecursionlimit(4000)
    build()

"""Separate comparative preference from rejection by an absolute score."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2281_switch_audit as A
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2282_selector_floor')
F = A.F
PANELS = [F.ROOT,A.J.Z.ROOT,A.ROOT]


def relative(v):
    return int(v[1]>v[0]+.05)


def trace(root):
    files = sorted((root/'online').glob('fixed-??.json.gz'))
    assert len(files)==12
    with np.load(F.BANK) as bank:
        actor = F.Credit(bank['x'],bank['y'],'online')
    records,changes = [],[]
    for i,f in enumerate(files):
        g = _read(f)
        for j,p in enumerate(g['points']):
            for k,c in enumerate(p['credit']):
                e = c['eligibility'] or {}
                if 'estimate' not in e:
                    continue
                q = np.array(e['estimate'])
                v = actor.predict(q)
                pick = actor.choose(q)[0]
                assert e['program']==pick==int(relative(v) and v[1]>.35)
                history = actor.memory
                actor.memory = []
                base = actor.predict(q)
                frozen = actor.choose(q)[0]
                actor.memory = history
                if frozen!=pick or relative(v)!=pick:
                    factors = []
                    for h,r in enumerate(records):
                        actor.memory = history[:h]+history[h+1:]
                        scores = actor.predict(q)
                        factors.append(dict(r,pivot=actor.choose(q)[0]!=pick,without=scores.tolist()))
                    actor.memory = history
                    changes.append(dict(i=i,j=j,k=k,launch=p['card']['id'],online=pick,
                        legal=c['legal'],frozen=frozen,relative=relative(v),values=v.tolist(),
                        initial=base.tolist(),factors=factors))
                records.append(dict(launch=p['card']['id'],leg=k,action=pick,paid=c['legal']))
                actor.feedback(q,pick,c['legal'])
        assert g['end']['credit_updates']==[[q.tolist(),k,r] for q,k,r in actor.memory]
    return files,dict(n=len(records),changes=changes)


def report():
    files = [Path(__file__),Path(F.__file__),Path(F.R.__file__),F.BANK,A.ROOT/'summary.json']
    result = {}
    for root in PANELS:
        paths,s = trace(root)
        files.extend(paths)
        result[root.name] = s
    return dict(pins=F.W.T.G.B.A.pins(files),panels=result)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['panels'].items():
        print(k,[(r['launch'],r['k'],r['frozen'],r['online'],r['relative'],r['legal'])
                  for r in v['changes']])

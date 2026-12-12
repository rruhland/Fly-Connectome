"""Trace whether the sign of an outcome agrees with its effect on preference."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2055_policy_audit as A
from .tt4_transfer_trial import _hash,_read,_write

F = A.F
ROOT = Path('artifacts/tt2058_changed_awards')


def report():
    src = A.ROOT/'summary.json'
    s = _read(src)
    with patch.object(A.J.R,'BANK',F.BANK):
        model = A.Check()
    matched = {(r['i'],r['j'],r['k']):r for r in s['changes']['frozen']}
    files = [Path(__file__),Path(A.__file__),src,F.BANK]
    records = s['summary']['online']['visits']
    effects = []
    for i,r in enumerate(records):
        f = F.ROOT/'online'/f"fixed-{r['i']:02}.json.gz"
        files.append(f)
        t = _read(f)['points'][r['j']]['windows'][r['k']]['ticks'][0]
        q = F.W.key([t],None,0)
        k,v = model.choose(q)
        base,b = model.choose(q,[])
        assert k==r['action'] and base==r['frozen']
        if k!=base:
            m = matched[r['i'],r['j'],r['k']]
            assert m['paid']==[False,True] and m['actions']==[k,base]
            hist = model.records
            factors = []
            for j,(_,a,y) in enumerate(hist):
                pick,w = model.choose(q,hist[:j]+hist[j+1:])
                toward = float((v[a]-v[1-a])-(w[a]-w[1-a]))
                factors.append(dict(index=j,source=records[j]['launch'],stroke=a,paid=y,
                    toward=toward,reversed=(toward>0)!=y,pivot=pick!=k))
            wins,losses = (model.choose(q,[z for z in hist if z[2]==sign])[0] for sign in (True,False))
            effects.append(dict(launch=r['launch'],index=i,chosen=k,frozen=base,online_values=v.tolist(),
                frozen_values=b.tolist(),wins=wins,losses=losses,factors=factors))
        model.records.append((q,k,r['legal']))
    return dict(pins=F.W.T.G.B.A.pins(files),effects=effects)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for r in s['effects']:
        print(r['launch'],r['chosen'],r['wins'],r['losses'],[a for a in r['factors'] if a['pivot']])

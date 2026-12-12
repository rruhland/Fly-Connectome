"""Keep all scores while withholding paired credit for a nonidentical bounce."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import tt864_transfer_course as T
from .tt4_transfer_trial import _read,_write,_hash

M,A,W = T.M,T.A,T.W
original = A.compare


def compare(a,b):
    changes,excluded = [],[]
    for i,(p,q) in enumerate(zip(a,b,strict=True)):
        if p['actions']!=q['actions']:
            t = next(n for n,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v)
            k = max(n for n,w in enumerate(p['windows']) if w['t']<=t)
            u,v = (pt['placements']['delivered'][k] for pt in (p,q))
            hashes = [W.A.receipts.arrival(pt['events'],d) for pt,d in ((p,u),(q,v))]
            if hashes[0]!=hashes[1]:
                assert i==8 and k==2 and t==274 and u['far_contact']==v['far_contact']
                assert p['card']==q['card'] and p['shot']==q['shot']
                assert p['windows'][k]['ticks'][0]==q['windows'][k]['ticks'][0]
                assert p['windows'][k]['t']==q['windows'][k]['t']==t
                x,y = u['near_bounce'],v['near_bounce']
                assert x['step']==y['step']==275
                diff = {key:float(max(abs(np.subtract(x[key],y[key])))) for key in x if x[key]!=y[key]}
                assert set(diff)=={'spin','velocity'} and max(diff.values())<1e-12
                excluded.append(dict(i=i,leg=k,t=t,hashes=hashes,differences=diff))
                continue
        changes += [dict(r,i=i) for r in original([p],[q])['changes']]
    return dict(changes=changes,gain=sum(v['paid']==[True,False] for v in changes),
          loss=sum(v['paid']==[False,True] for v in changes),excluded=excluded,
          opening_loss=sum(v['paid']==[False,True] and not v['leg'] for v in changes))


def run():
    with (patch.multiple(M,ROOT=T.ROOT,PLAN=T.PLAN,ROLES=T.ROLES,Memory=T.U.Memory),
          patch.object(M.J.D,'Motor',T.X.M.Motor),patch.object(A,'compare',compare)):
        T.report()
    f = T.ROOT/'summary.json'
    s = _read(f)
    assert [len(s['paired'][k]['excluded']) for k in T.ROLES[1:]]==[0,1,0]
    _write(T.ROOT/'audit.json',dict(summary=_hash(f),source=_hash(Path(__file__)),
          decision='Preserve every game and original gate. Remove only cold '
          'index eight leg two from first divergence analysis, where two '
          'post-action bounce components disagree. No paired credit.'))


if __name__=='__main__':
    run()

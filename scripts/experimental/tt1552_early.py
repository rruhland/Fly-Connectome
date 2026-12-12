"""Test starts on measured earlier packets on unresolved TT1550 launches."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1550_departure as B
from .tt4_transfer_trial import _hash, _read, _write

P,D,H = B.P,B.D,B.H
ROOT = Path("artifacts/tt1552_early")
DATA = ROOT / "lessons.npz"


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor("prior"), P.cache._env(a).engine.predict
    coef = H.C.S.R.Arm().coef
    rows,bank = [],[]
    tried = _read(B.ROOT/'summary.json')['rows']
    solved = {s['prefix'] for s in tried if s['legal']}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),H.C.L.O.S.enabled(a):
        for r,pt,w,_,_ in B.cases(m):
            if not B.gap(r) or r['prefix'] in solved:
                continue
            prev = None
            for y in (.4,.8,1.2):
                i = next(i for i,t in enumerate(w['pre']) if t['x'] and t['x'][1]<y and t['x'][4]<-1.)
                offset = i-len(w['pre'])
                if offset == prev or i == 0:
                    continue
                prev = offset
                t = w['pre'][i]
                end = H.C.C.B.L.prefix(a,pt,r['k'],offset)
                c = P.cache._Cut.capture(a,D.args(w,m,offset))
                latch = P.V.table_contact(pt['events'],end)
                H.C.C.check(a,sim,r,pt,dict(w,t=end),c,latch)
                def score(z):
                    return D.score(a,sim,c,latch,B.motion(t['x'],t['ref'],m.limits,coef,z))
                report,original,chosen = B.lesson(score,1550000+r['launch'])
                rows.append(dict(launch=r['launch'],k=r['k'],prefix=r['prefix'],offset=offset,
                                 trigger=y,prior=bool(r['paid']),**report))
                bank.append(dict(x=t['x'],ref=t['ref'],q=t['q'],original=original,chosen=chosen,
                                 drives=B.motion(t['x'],t['ref'],m.limits,coef,[original,chosen])))
                print(r['launch'],offset,round(process_time()-start,2),report,flush=True)
                if report['legal']:
                    break
    np.savez_compressed(DATA,coef=coef,limits=m.limits,**{k:np.array([v[k] for v in bank]) for k in bank[0]})
    files = [Path(__file__),Path(B.__file__),B.ROOT/'summary.json',DATA]
    _write(ROOT/'summary.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    run()

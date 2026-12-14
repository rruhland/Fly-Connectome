"""CL028. Identical motor and ablation tapes on clamp versus simulated stand."""
from pathlib import Path
from time import process_time
import sys
import json

import numpy as np

from . import stand, latency_transfer
from .stand import read, digest

ROOT = Path('artifacts/cl028_body_transfer')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'practice.npz'


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    model, perm = s.models()
    _,_,optics,_ = s.F.E.bank()
    _,initial,_ = s.L.get_base()
    with np.load(s.DATA) as f,np.load(latency_transfer.DATA) as l,np.load(stand.DATA) as d:
        held,rapid,low = f['legal'][:,:4],l['paid'][:,0,0],d['win'][:,0]
    with np.load(t.P.F.BANK) as f:
        bank = dict(f)
    a,m,sim,stock = stand.setup(t)
    original = s.L.P.cache._env(stock).engine.predict
    assert a.model.geom('cl026_support').id in sim.second
    guards = [ArmClearance(obj.model) for obj in (stock,a)]
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    assert len(groups)==61
    groups += list(s.samples(m))
    assert len(groups)==203
    records,rows = [],[]
    n = 0
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,p,w,c,latch) in enumerate(groups):
            tick = w['ticks'][0]
            key = s.W.key([tick],None,0)
            q,eta = s.K.predict(tick['x'],optics)
            z = np.vstack([initial,model['base'],s.L.infer(key,perm),s.L.infer(key,model)])
            if i<61:
                np.testing.assert_allclose(q,t.P.K.predict(tick['x'],bank)[0],atol=1e-10)
                rapid_model = {k:bank['motor_'+k] for k in ('base','x','coef')}
                np.testing.assert_allclose(z[-1],t.L.infer(t.W.M.key(tick,bank['center']),rapid_model)[0],
                                           atol=1e-10)
            moves = s.T.motion(tick['ref'],m.limits,q,eta,z)
            d = stand.relocate(a,c)
            stand.verify(a,stock,c,d)
            wins,stress = np.zeros((2,4),bool),np.zeros((2,4,2),bool)
            bad = []
            for b,(arena,engine,cut) in enumerate(((stock,original,c),(a,sim,d))):
                bad.append(guards[b].violations(arena.data,update=False))
                if bad[-1]:
                    continue
                with s.L.P.T.course(arena):
                    wins[b] = s.D.score(arena,engine,cut,latch,moves)['legal']
                    if wins[b].any():
                        for j,dz in enumerate((-.001,.001)):
                            shifted = t.A.shifted(arena,cut,dz)
                            stress[b,wins[b],j] = s.D.score(arena,engine,shifted,latch,moves[wins[b]])['legal']
            height = float(t.W.V.flight(tick['x'])[1])
            if i<61:
                assert wins[0,3]==rapid[i]
                if height<=t.P.LIMIT:
                    assert wins[1,3]==low[n]
                    n += 1
            else:
                np.testing.assert_array_equal(wins[0],held[i-61])
            rows.append(dict(prefix=r['prefix'],panel=r['panel'],launch=r['launch'],
                             height=height,low=height<=t.P.LIMIT,violations=bad))
            records.append(dict(win=wins,stress=stress,onset=tick['x'],z=z))
            if i%20==0:
                print(i,round(process_time()-start,2),flush=True)
    assert n==34
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),Path(stand.__file__),PLAN,DATA,stand.DATA,s.DATA,latency_transfer.DATA,
             s.L.DATA,t.P.F.BANK,Path(s.__file__),Path(s.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,rows=rows,cpu=process_time()-start,
                        limit=t.P.LIMIT),indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()

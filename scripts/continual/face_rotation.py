"""CL590. Project through-contact rates using an optically learned tool map."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import os
import sys
import numpy as np
from . import edge_teacher as lab
from .edge_teacher import CHECKS,engine,cuts,digest,worker

ROOT = Path('artifacts/cl590_face_rotation')
DOSES = (0.,.5,1.,-1.)


def correction(tangent,rates):
    center,normal = tangent[:3],tangent[3:]
    cost = normal.T@normal
    # A .2 m lever arm sets the units of the translation penalty.
    matrix = cost + center.T@center/.2**2 + .04*np.eye(5)
    return -rates@np.linalg.solve(matrix,cost).T


def issue(arm,limits,ref,u,clock,doses=DOSES):
    stride,lo,hi = limits[:,:5]
    j = round(clock)
    assert 14<=j<=len(u)-2
    ref = np.array(ref[:5])
    for a in u[:j-14]:
        ref = np.clip(ref+stride*a,lo,hi)
    target = ref.copy()
    for a in u[j-14:j]:
        target = np.clip(target+stride*a,lo,hi)
    delta = np.zeros_like(u)
    delta[j-6:j+2] = correction(arm.tangent(target),u[j-6:j+2]*stride)/stride
    delta[j-14:j-6] = -delta[j-6:j].sum(0)/8
    altered = np.clip(u+np.array(doses)[:,None,None]*delta,-.8,.8)
    # Advance the same bounded reference used by the physical interface.
    state = np.broadcast_to(ref,(len(altered),5)).copy()
    for t in range(j-14,j+2):
        altered[:,t] = np.clip(altered[:,t],(lo-state)/stride,(hi-state)/stride)
        state += altered[:,t]*stride
    altered[np.asarray(doses)==0] = u
    return altered


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP,body.MODEL}
    files.update(Path(o.__file__) for o in (body,lab,engine,worker,cuts,cuts.recorder,cuts.revise,cuts.live,
        engine.access,engine.access.stand,engine.native,advance,advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    arm = body.Arm()
    train = worker.training(files)
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                uid = p['card']['id']
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                u = cuts.command(train,p,tick,r)
                ref = p['obs'][tick][3]
                batch = issue(arm,hand.limits,ref,u,r['clock'])
                assert abs(batch).max()<=.800000001
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                awards,rotation = [],[]
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    for dz in CHECKS:
                        out,pre = advance.extended(a,sim,cut if not dz else t.A.shifted(a,cut,dz),False,batch)
                        ap = out['approach']
                        speed = np.linalg.norm(np.cross(pre[:,9:12],ap[:,7:10]),axis=1)
                        hit = ap[:,18]==1
                        assert np.isfinite(speed[hit]).all()
                        rotation.append(np.where(hit,speed,-1.))
                        awards.append(out['legal'].astype(bool))
                rows.append(dict(id=uid,leg=j,game=int(s['index'][0]),u=batch.tolist(),
                                 award=np.stack(awards,axis=1).tolist(),rate=np.stack(rotation,axis=1).tolist()))
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

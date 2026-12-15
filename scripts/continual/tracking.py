"""CL033. A one-attempt joint tracking memory for teacher-led practice."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import upper_access as u
from .stand import setup, DELTA, relocate, verify, digest, read

ROOT = Path('artifacts/cl033_tracking')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'tracking.npz'
ROLES = ('carry','wins','faults','frozen','reset','plain','ramp')


def mirror(q):
    s = 1. if q[0]>0 else -1.
    return np.array([s,1.,1.,1.,s])


def update(memory,q,error,win,train):
    for i,role in enumerate(ROLES):
        if role in ('ramp','plain') or role=='wins' and not win[i] or role=='faults' and win[i]:
            continue
        if role=='frozen' and not train or not np.isfinite(error[i]).all():
            continue
        increment = np.clip(.5*error[i]*mirror(q),-.04,.04)
        memory[i] = np.clip(memory[i]+increment,-.12,.12)


def drive(model,target):
    q,n = target[7:12],target[15:18]
    tangent = model.tangent(q)
    normal_sign = np.sign(model.pose(q)[0,4])
    lever = n@tangent[:3]-normal_sign*(target[1:4]-target[12:15])@tangent[3:]
    rate = (target[19]+.1)*lever/(lever@lever)/60
    return np.clip(rate,-.069,.069)


def motion(ref,limits,q,t,rate,memory):
    stride,lo,hi = limits[:,:5]
    center = q+memory*mirror(q)
    u = np.empty((len(center),32,5))
    current = np.broadcast_to(ref[:5],center.shape).copy()
    for k in range(32):
        goal = np.clip(center+np.clip(k+1+2.-t,-6.,3.)*rate,lo,hi)
        cmd = np.clip((goal-current)/stride,-.8,.8)
        current += cmd*stride
        u[:,k] = cmd
    return u


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt1065_rotary_transfer as body
    assert all(digest(f)==h for f,h in read(u.ROOT/'cases.json')['pins'].items())
    model = body.Arm()
    model.coef[:3,0] += DELTA
    a,m,sim,stock = setup(s)
    assert a.model.geom('cl026_support').id in sim.second
    with s.P.B.study():
        groups = list(s.D.load(m,0))
    with s.X.study():
        groups += list(s.D.load(m,0))
    with np.load(u.DATA) as f:
        ids,targets,check = f['index'],f['windows'][:,1,3],f['check'][:,1]
    rows = read(u.phase.base.ROOT/'cases.json')['rows']
    memory = np.zeros((len(ROLES),5))
    records = []
    reset = False
    with s.L.P.T.course(a),s.L.P.S.C.NEAR.local.partner.enabled([]):
        for index,witness,cad in zip(ids,targets,check,strict=True):
            r,p,w,c,latch = groups[index]
            assert r['prefix']==rows[index]['prefix']
            train = r['panel']=='tt2260'
            if not train and not reset:
                memory[ROLES.index('reset')] = 0
                reset = True
            if not cad[0]>=-.003:
                continue
            d = relocate(a,c)
            verify(a,stock,c,d)
            q,t = witness[7:12],witness[0]*60
            rate = drive(model,witness)
            ref = w['ticks'][0]['ref']
            tapes = motion(ref,m.limits,q,t,rate,memory)
            center = q-[0.,.065,.065,0.,0.]
            tapes[-1] = s.P.T.motion(ref,m.limits,center,t,np.zeros(10))[0]
            trace = np.full((len(ROLES),120,17),np.nan)
            native = sim.trajectories
            def traced(*args,**kwargs):
                return native(*args,traces=trace,**kwargs)
            with patch.object(sim,'trajectories',traced):
                obs = s.D.score(a,sim,d,latch,tapes)
            audit,twist = s.C.trial(a,sim,d,latch,tapes)
            np.testing.assert_array_equal(obs['legal'],audit['legal'])
            np.testing.assert_allclose(obs['approach'],audit['approach'],atol=1.e-9)
            np.testing.assert_allclose(trace[:,0,6:11],
                       np.tile(w['ticks'][0]['q'][:5],(len(ROLES),1)),atol=1e-10)
            k = int(np.floor(t-1))
            assert 0<k<32
            encoder = trace[:,k,6:11]
            error = q+(k-t)*rate-encoder
            win = obs['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for j,dz in enumerate((-.001,.001)):
                    shifted = s.A.shifted(a,d,dz)
                    stress[win,j] = s.D.score(a,sim,shifted,latch,tapes[win])['legal']
            records.append(dict(index=index,train=train,rate=rate,k=k,encoder=encoder,error=error,
                        before=memory.copy(),approach=obs['approach'],motion=twist,stress=stress,win=win))
            update(memory,q,error,win,train)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),PLAN,DATA,u.DATA,u.phase.DATA,body.MODEL,Path(s.P.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()

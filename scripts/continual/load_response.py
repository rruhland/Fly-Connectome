"""CL046. Small angular and timing changes after loading."""
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import payload as p, payload_score as audit
from .payload import read,digest

ROOT = Path('artifacts/cl046_load_response')
PLAN = ROOT/'PROTOCOL.md'
JOBS = [('original',0),('heavy',0),('original',1),('light',1)]
ACTIONS = ('unchanged','positive','negative','earlier','later')


def variants(q,eta):
    return [(q+np.array([0.,0.,0.,pitch,0.]),eta+dt)
            for pitch,dt in [(0.,0.),(.03,0.),(-.03,0.),(0.,-.25),(0.,.25)]]


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    cpu = os.sched_getaffinity(0)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    role,b = JOBS[slot]
    source,info = audit.load(role)
    rows = read(p.base.ROOT/'cases.json')['rows']
    motor,_ = s.models()
    _,_,optics,_ = s.F.E.bank()
    m,worlds,settings = p.arenas(t,s,role)
    os.sched_setaffinity(0,cpu)
    assert settings==info['settings']
    a,sim = worlds[b]
    groups = p.groups(t,s,m)
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,((r,pt,w,c,latch),row) in enumerate(zip(groups,rows,strict=True)):
            assert row['prefix']==r['prefix']
            tick = w['ticks'][0]
            q,eta = s.K.predict(tick['x'],optics)
            z = s.L.infer(s.W.key([tick],None,0),motor)[0]
            tapes = np.vstack([s.T.motion(tick['ref'],m.limits,v,at,z) for v,at in variants(q,eta)])
            assert np.max(abs(tapes))<=.8
            np.testing.assert_array_equal(tapes[0],source['tape'][i])
            cut = p.stand.relocate(a,c) if b else c
            obs,trace = t.C.R.trial(a,sim,cut,latch,tapes)
            win = obs['legal'].astype(bool)
            assert win[0]==source['win'][i,b]
            np.testing.assert_allclose(trace[0,1:9,6:11],source['encoder'][i,b,:8],atol=1.e-10)
            stress = np.zeros((len(ACTIONS),2),bool)
            stress[0] = source['stress'][i,b]
            attempts = np.flatnonzero(win[1:])+1
            if len(attempts):
                for j,dz in enumerate((-.001,.001)):
                    alt = t.A.shifted(a,cut,dz)
                    stress[attempts,j] = s.D.score(a,sim,alt,latch,tapes[attempts])['legal']
            assert np.isfinite(trace[:,:9,6:16]).all()
            records.append(dict(win=win,stress=stress,encoder=trace[:,1:9,6:11],
                                ref=trace[:,:8,11:16],approach=obs['approach']))
            if i%50==0:
                print(slot,i,round(process_time()-start,2),flush=True)
    data = ROOT/f'{slot}.npz'
    np.savez_compressed(data,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files = [PLAN,Path(__file__),Path(p.__file__),Path(audit.__file__),data,
             p.ROOT/f'{role}.json',Path(t.C.R.__file__),Path(s.K.__file__),Path(s.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/f'{slot}.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start,job=[role,b]),
                                                indent=2,allow_nan=False)+'\n')
    worlds[1][0].close()


if __name__=='__main__':
    run(int(sys.argv[1]))

"""CL045. Change the two masses before compilation, then replay the direct motor."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import body_transfer as base, stand
from .stand import read, digest

ROOT = Path('artifacts/cl045_payload')
PLAN = ROOT/'PROTOCOL.md'
LOADS = dict(original=(.10,.015),light=(.10*85/115,.015*85/115),
             heavy=(.10*160/115,.015*160/115),handle=(.10,.060))


@contextmanager
def payload(role):
    from scripts.experimental import tt19_so101 as body
    original = body._paddle

    def paddle(document,grasp):
        original(document,grasp)
        parent = document.find("worldbody/body[@name='learner_paddle']")
        for name,kg in zip(('learner_racket','learner_handle'),LOADS[role],strict=True):
            elem = parent.find(f"geom[@name='{name}']")
            assert float(elem.get('mass'))==(.10 if name=='learner_racket' else .015)
            elem.set('mass',str(kg))

    with patch.object(body,'_paddle',paddle):
        yield


def parameters(model,role):
    part = model.body('learner_paddle')
    blade,handle = LOADS[role]
    np.testing.assert_allclose(part.mass,[blade+handle],atol=1.e-12)
    assert np.all(part.inertia>0.)
    return dict(mass=float(part.mass[0]),com=part.ipos.tolist(),inertia=part.inertia.tolist(),
                orientation=part.iquat.tolist(),blade=model.geom('learner_racket').pos.tolist())


def arenas(t,s,role):
    with payload(role):
        a,m,sim,stock = stand.setup(t)
        original = s.L.P.cache._env(stock).engine.predict
    assert a.model.geom('cl026_support').id in sim.second
    measurements = [parameters(arena.model,role) for arena in (stock,original,a,sim)]
    assert all(x==measurements[0] for x in measurements)
    return m,[(stock,original),(a,sim)],measurements[0]


def groups(t,s,m):
    with t.P.B.study():
        items = list(t.D.load(m,0))
    with t.X.study():
        items += list(t.D.load(m,0))
    assert len(items)==61
    items += list(s.samples(m))
    assert len(items)==203
    return items


def evaluate(t,s,arena,sim,cut,latch,tapes):
    with patch.object(t.C.V,'compiled',t.C.instrument):
        obs,trace = t.C.R.trial(arena,sim,cut,latch,tapes)
    win = obs['legal'].astype(bool)
    stress = np.zeros((len(win),2),bool)
    if win.any():
        for j,dz in enumerate((-.001,.001)):
            alt = t.A.shifted(arena,cut,dz)
            stress[win,j] = s.D.score(arena,sim,alt,latch,tapes[win])['legal']
    return dict(win=win,stress=stress,motion=trace[:,0,:15],approach=obs['approach'],
                encoder=trace[:,1:,6:11])


def run(role):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    meta = read(base.ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(base.DATA) as f:
        old = dict(f)
    _,_,optics,_ = s.F.E.bank()
    motor,_ = s.models()
    m,worlds,settings = arenas(t,s,role)
    print(role,settings,flush=True)
    stock,a = [world for world,_ in worlds]
    guards = [ArmClearance(x.model) for x in (stock,a)]
    records = []
    items = groups(t,s,m)
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,((r,p,w,c,latch),row) in enumerate(zip(items,meta['rows'],strict=True)):
            assert row['prefix']==r['prefix']
            tick = w['ticks'][0]
            np.testing.assert_array_equal(tick['x'],old['onset'][i])
            q,eta = s.K.predict(tick['x'],optics)
            z = s.L.infer(s.W.key([tick],None,0),motor)[0]
            np.testing.assert_array_equal(z,old['z'][i,-1])
            tapes = s.T.motion(tick['ref'],m.limits,q,eta,z)
            assert tapes.shape==(1,32,5) and abs(tapes).max()<=.8
            d = stand.relocate(a,c)
            stand.verify(a,stock,c,d)
            results = []
            for b,((world,sim),cut) in enumerate(zip(worlds,[c,d],strict=True)):
                assert not guards[b].violations(world.data,update=False)
                with s.L.P.T.course(world):
                    rec = evaluate(t,s,world,sim,cut,latch,tapes)
                if role=='original':
                    for k in ('win','stress'):
                        np.testing.assert_array_equal(rec[k][0],old[k][i,b,-1])
                results.append(rec)
            records.append(dict(q0=tick['q'],ref=tick['ref'],tape=tapes[0],eta=eta,
                     **{k:np.stack([r[k][0] for r in results]) for k in results[0]}))
            if i%50==0:
                print(i,round(process_time()-start,2),flush=True)
    data = ROOT/f'{role}.npz'
    np.savez_compressed(data,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files = [data,PLAN,Path(__file__),Path(stand.__file__),base.DATA,base.ROOT/'cases.json',
             Path(t.C.__file__),Path(t.C.R.__file__),Path(s.T.__file__),Path(s.L.__file__),s.L.DATA,
             Path('scripts/experimental/tt19_so101.py')]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/f'{role}.json').write_text(json.dumps(dict(pins=pins,settings=settings,
                      cpu=process_time()-start),indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run(sys.argv[1])

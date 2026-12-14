"""CL026. Replay the same onset with a displaced arm on a fixed stand."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import braking
from .mount_window import OFFSETS, digest, read

ROOT = Path('artifacts/cl026_stand')
DATA = ROOT/'practice.npz'
PLAN = ROOT/'PROTOCOL.md'
DELTA = np.array([0.,-.130,-.060])
BRANCHES = ('original','translated','teacher')


def setup(s):
    from scripts.experimental import tt20_fixture as fixture
    old = fixture.TT20Arena._model_document

    def document(arena):
        tree = old(arena)
        world = tree.find('worldbody')
        base = world.find("body[@name='learner_base']")
        p = np.fromstring(base.get('pos'),sep=' ')+DELTA
        assert p[1]+.07 < -arena.plant.table_half_length
        base.set('pos',fixture._vector(p))
        arena.base_depth,arena.base_height = -p[1],p[2]
        stand = world.find("body[@name='tt20_table_end_clamp']")
        stand.clear()
        # TT29 includes this support body by name in its native CAD guard.
        stand.set('name','tt20_table_end_clamp')
        half = (p[2]-.0024)/2
        fixture._box(stand,'cl026_support',(0.,p[1],half),(.09,.07,half),(.3,.3,.3))
        return tree

    from scripts.experimental import tt37_opponent
    stock,m,_ = s.L.setup(0)
    with patch.object(fixture.TT20Arena,'_model_document',document):
        arena = tt37_opponent.arena()
    return arena,m,s.L.P.cache._env(arena).engine.predict,stock


def relocate(a,c):
    c.restore(a)
    j = a.model.joint('learner_paddle_free').qposadr[0]
    a.data.qpos[j:j+3] += DELTA
    return type(c).capture(a,c.args)


def verify(a,stock,c,d):
    import mujoco
    from scripts.experimental.tt19_so101 import GRIP_BODY
    for arena,cut in ((a,d),(stock,c)):
        cut.restore(arena)
        mujoco.mj_forward(arena.model,arena.data)
    j = a.model.joint('learner_paddle_free').qposadr[0]
    diff = np.zeros_like(a.data.qpos)
    diff[j:j+3] = DELTA
    np.testing.assert_allclose(a.data.qpos-stock.data.qpos,diff,atol=1e-12)
    np.testing.assert_array_equal(a.data.qvel,stock.data.qvel)
    np.testing.assert_array_equal(a.data.ctrl,stock.data.ctrl)
    np.testing.assert_array_equal(a.ball,stock.ball)
    np.testing.assert_array_equal(a.data.eq_active,stock.data.eq_active)
    assert a.data.eq_active[a.model.equality('tt19_grasp').id]
    assert a.data.time==stock.data.time and a.model.opt.timestep==stock.model.opt.timestep
    for field,name in [('body',GRIP_BODY),('geom','learner_racket'),('body','learner_base')]:
        new = getattr(a.data,field)(name)
        old = getattr(stock.data,field)(name)
        np.testing.assert_allclose(new.xpos-old.xpos,DELTA,atol=1e-12)
        np.testing.assert_allclose(new.xmat,old.xmat,atol=1e-12)


def displaced(flight,x):
    world = np.array(x,dtype=float)
    world[1] -= DELTA[1]
    y = flight(world).copy()
    y[1] -= DELTA[2]
    return y


def teacher(witness):
    q = witness[7:12].copy()
    q[1:3] -= .065
    return q,witness[0]*60


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s
    from . import stand_windows as mount_window
    a,m,sim,stock = setup(s)
    np.testing.assert_array_equal(sim.model.body('learner_base').pos,a.model.body('learner_base').pos)
    assert a.model.geom('cl026_support').id in sim.second
    clear = read(ROOT/'clearance.json')
    assert clear['delta']==DELTA.tolist() and clear['shoulder_min']>0
    assert not any(r['violations'] for r in clear['rows'])
    items = s.cases(m)
    with np.load(s.P.F.BANK) as f, np.load(mount_window.DATA) as w, np.load(braking.DATA) as old:
        bank,targets,baseline = dict(f),w['witness'][1,:,4],dict(old)
        np.testing.assert_array_equal(w['delta'][1],DELTA)
    rows = read(braking.ROOT/'cases.json')['rows']
    np.testing.assert_array_equal(baseline['limits'],m.limits)
    original = s.W.V.flight
    records = []
    with s.L.P.T.course(a),s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c,latch,initial,pose,eta,base,key,_) in enumerate(items):
            assert r['prefix']==rows[i]['prefix']
            for k,v in dict(pose=pose,eta=eta,base=base,ref=initial).items():
                np.testing.assert_allclose(v,baseline[k][i],atol=1e-10,rtol=0.)
            d = relocate(a,c)
            verify(a,stock,c,d)
            x = r['onset']
            with patch.object(s.W.V,'flight',lambda x:displaced(original,x)):
                target = s.P.K.predict(x,bank)
            present = np.isfinite(targets[i]).all()
            goals = [(pose,eta),target,teacher(targets[i]) if present else target]
            z = np.vstack([base,baseline['z'][:,:10]])
            tapes = np.vstack([s.P.T.motion(initial,m.limits,q,t,z) for q,t in goals])
            assert tapes.shape==(len(BRANCHES)*64,32,5) and np.max(np.abs(tapes))<=.8
            obs,twist = s.C.trial(a,sim,d,latch,tapes)
            win = obs['legal'].astype(bool)
            if not present:
                win[-64:] = False
                obs['approach'][-64:] = np.nan
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for j,dz in enumerate((-.001,.001)):
                    stress[win,j] = s.D.score(a,sim,s.A.shifted(a,d,dz),latch,tapes[win])['legal']
            records.append(dict(win=win,stress=stress,motion=twist,approach=obs['approach'],
                                departure=obs['exit'],goals=np.array([np.r_[q,t] for q,t in goals]),
                                witness=present,onset=x,forecast=displaced(original,x)))
            print(i,win.reshape(3,64).sum(1),stress.all(1).reshape(3,64).sum(1),
                  round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = (DATA,PLAN,Path(__file__),mount_window.DATA,Path(mount_window.__file__),
             ROOT/'clearance.json',ROOT/'rejected.json',ROOT/'geometry/cases.json',braking.DATA,braking.ROOT/'cases.json',
             s.P.F.BANK,Path(s.P.T.__file__),Path(s.P.K.__file__),Path(s.W.V.__file__),
             Path(s.C.__file__),Path(s.__file__),Path('scripts/experimental/tt20_fixture.py'))
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start,
                delta=DELTA.tolist(),branches=BRANCHES,timestep=a.model.opt.timestep),
                indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()

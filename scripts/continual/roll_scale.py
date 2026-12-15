"""CL071. Matched opportunities for roll transfer at two new magnitudes."""
import sys
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import support as b, relative_action as rel
from .live_score import digest,_read,_write

ROOT = Path('artifacts/cl071_roll_scale')
PLAN = ROOT/'PROTOCOL.md'
TWIST = np.array([1,-1,3,-3,0])
ACTIONS = np.arange(-3,4)
BASE = rel.v.e.base
CAP = rel.v.cap


def check(model,step):
    from scipy.spatial.transform import Rotation
    blade = model.geom('learner_racket')
    np.testing.assert_allclose(blade.pos,[0,0,-.098])
    n = Rotation.from_quat(np.roll(blade.quat,-1)).as_matrix()[:,2]
    np.testing.assert_allclose(n,Rotation.from_rotvec([0.,0.,step*.06]).apply(
        np.sqrt(.5)*np.array([1.,1.,0.])),atol=2.e-7)
    np.testing.assert_allclose(model.body('learner_paddle').mass,[.115])
    np.testing.assert_allclose(model.joint('learner_wrist_roll').axis,[0,0,1])
    return dict(normal=n.tolist(),inertia=model.body('learner_paddle').inertia.tolist())


def motions(player,bank,tick,limits):
    q,eta = player.Q.K.predict(tick['x'],bank)
    v = player.W.M.key(tick,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = player.Q.L.infer(v,model)[0]
    u = np.concatenate([player.Q.T.motion(tick['ref'],limits,q-.06*k*np.eye(5)[4],eta,z) for k in ACTIONS])
    np.testing.assert_array_equal(u[3],player.gesture(tick,limits,bank,1))
    assert u.shape==(7,32,5) and abs(u).max()<=.8
    return u


def cases(s,m,a,long,files):
    meta = BASE.ROOT/'cases.json'
    rows = _read(meta)['rows']
    prior = set(r['launch'] for r in rows[61:148])
    for j,(r,_,w,c,latch) in enumerate(s.samples(m),61):
        if j<148:
            continue
        assert rows[j]['prefix']==r['prefix'] and r['launch'] not in prior
        yield j,r['launch'],w,b.stand.relocate(a,c),latch
    with np.load(b.DATA) as f:
        orig = dict(f)
    for i,(key,_,w,c,latch,_) in enumerate(b.records(m,long,files)):
        np.testing.assert_array_equal(key,orig['index'][i])
        assert orig['launch'][i] not in prior
        yield 203+i,orig['launch'][i],w,c,latch


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt19_so101 as body
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    step = int(TWIST[slot])
    with longer_neck(),patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+.06*step):
        a,m,sim,stock = b.stand.setup(t)
    settings = check(a.model,step)
    assert settings==check(sim.model,step)
    assert a.model.geom('cl026_support').id in sim.second
    guard = ArmClearance(a.model)
    ref = CAP.v.c.ROOT/'protocol.json'
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = CAP.v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    src = [BASE.ROOT/'cases.json',b.ROOT/'checks.json']
    for file in src:
        assert all(digest(k)==h for k,h in _read(file)['pins'].items())
    with np.load(player.BANK) as f,np.load(b.DATA) as g:
        bank,orig = dict(f),dict(g)
    files = {PLAN,ref,player.BANK,b.DATA,*src,Path(__file__)}
    files.update(Path(o.__file__) for o in (body,b,b.stand,t.D,t.A,long,player,player.Q.T,CAP,CAP.v,CAP.v.c))
    saved = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,launch,w,c,latch in cases(s,m,a,long,files):
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = motions(player,bank,tick,m.limits)
            if i>=203:
                np.testing.assert_array_equal(u[3],orig['u'][i-203])
            c.restore(a)
            mj.mj_forward(a.model,a.data)
            np.testing.assert_allclose(a.joints,tick['q'],atol=1.e-10)
            valid = not guard.violations(a.data,update=False)
            frame = CAP.v.capture(mj,views,np.eye(3))
            mask = np.packbits(CAP.red(frame),axis=-1)
            assert mask.shape==(288,48)
            wins = np.zeros(7,bool)
            stress = np.zeros((7,2),bool)
            if valid:
                wins = t.D.score(a,sim,c,latch,u)['legal'].astype(bool)
                if wins.any():
                    for j,dz in enumerate((-.001,.001)):
                        alt = t.A.shifted(a,c,dz)
                        stress[wins,j] = t.D.score(a,sim,alt,latch,u[wins])['legal']
            saved.append(dict(index=i,launch=launch,valid=valid,mask=mask,win=wins,stress=stress,u=u))
    assert len(saved)==96
    data = ROOT/f'trials-{slot}.npz'
    np.savez_compressed(data,**{k:np.stack([d[k] for d in saved]) for k in saved[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,step=step,settings=settings,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,step,process_time()-start,flush=True)
    views.renderer.close()
    a.close()
    t.L.P.S.M.WORLD[1].__exit__(None,None,None)


if __name__=='__main__':
    run(int(sys.argv[1]))

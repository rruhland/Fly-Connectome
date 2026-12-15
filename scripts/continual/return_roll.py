"""CL074. Carry one observation of a bounce to the next table encounters."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import impulse_roll as observer, roll_scale as base
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl074_return_roll')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('stay','after_miss','sign','reverse','appearance','after_success','after_nearest','exact')


def offsets(groups,slot):
    # Treatment assignment is fixed irrespective of the award in the source game.
    bare = groups['new_none'][slot]['impact']['estimate']
    scaled = groups['new_scaled'][slot]
    nearest = groups['new_nearest'][slot]
    return np.array([0.,bare,.12*np.sign(bare),-bare,scaled['before'],
                     scaled['impact']['estimate'],nearest['impact']['estimate']])


def controls(player,tick,limits,bank,rolls):
    q,eta = player.Q.K.predict(tick['x'],bank)
    v = player.W.M.key(tick,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = player.Q.L.infer(v,model)[0]
    u = np.concatenate([player.Q.T.motion(tick['ref'],limits,q-np.eye(5)[4]*angle,eta,z) for angle in rolls])
    np.testing.assert_array_equal(u[0],player.gesture(tick,limits,bank,1))
    assert u.shape==(len(ROLES),32,5) and abs(u).max()<=.8
    return u


def run(slot):
    sys.setrecursionlimit(5000)
    start = process_time()
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt19_so101 as body
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    src = observer.ROOT/'results.json'
    prior = _read(src)
    assert all(digest(k)==h for k,h in prior['pins'].items())
    assert prior['transfer'] and prior['replace']
    learned = offsets(prior['groups'],slot)
    angle = observer.job.ANGLES[slot]
    rolls = np.r_[learned,angle]
    with observer.job.scene(slot):
        a,m,sim,stock = base.b.stand.setup(t)
    settings = base.check(a.model,angle/.06)
    assert settings==base.check(sim.model,angle/.06)
    assert a.model.geom('cl026_support').id in sim.second
    guard = ArmClearance(a.model)
    reference = base.ROOT/'trials-4.npz'
    with np.load(player.BANK) as f,np.load(reference) as g:
        bank,orig = dict(f),dict(g)
    files = {PLAN,player.BANK,src,reference,base.BASE.ROOT/'cases.json',Path(__file__)}
    files.update(Path(o.__file__) for o in (body,observer.job,base,base.b,base.b.stand,t.D,t.A,long,player,player.Q.T))
    saved = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,launch,w,c,latch in base.cases(s,m,a,long,files):
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = controls(player,tick,m.limits,bank,rolls)
            np.testing.assert_array_equal(u[0],orig['u'][i-148,3])
            assert launch==orig['launch'][i-148]
            c.restore(a)
            mj.mj_forward(a.model,a.data)
            np.testing.assert_allclose(a.joints,tick['q'],atol=1.e-10)
            assert not guard.violations(a.data,update=False)
            wins = t.D.score(a,sim,c,latch,u)['legal'].astype(bool)
            stress = np.zeros((len(u),2),bool)
            if wins.any():
                for k,dz in enumerate((-.001,.001)):
                    alt = t.A.shifted(a,c,dz)
                    stress[wins,k] = t.D.score(a,sim,alt,latch,u[wins])['legal']
            saved.append(dict(index=i,launch=launch,win=wins,stress=stress,u=u))
    assert len(saved)==96
    data = ROOT/f'trials-{slot}.npz'
    np.savez_compressed(data,**{k:np.stack([d[k] for d in saved]) for k in saved[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,rolls=rolls.tolist(),settings=settings,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,process_time()-start,flush=True)
    a.close()


if __name__=='__main__':
    run(int(sys.argv[1]))

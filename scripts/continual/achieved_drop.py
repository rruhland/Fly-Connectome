"""CL414. Switch from active table to wrist RGB without resetting the learned model."""
from pathlib import Path
from copy import deepcopy
from contextlib import closing
from unittest.mock import patch
from time import process_time
import sys
import os
import numpy as np
from . import achieved_score as table,probe_drop as job
from .probe_drop import actor,w,prior,response,optical,digest,_read,_write

ROOT = Path('artifacts/cl414_achieved_drop')
ROLES = ('online','frozen','initial','cold','fixed')
PROFILES = (dict(gravity=.918,mass=1.08,paddle_mass=1.14,drag=1.17,gain=.94,friction=.78,damping=.76,delay_steps=1),
            dict(gravity=1.072,mass=.96,paddle_mass=1.15,drag=.84,gain=.93,friction=1.16,damping=1.44,delay_steps=2))


def models(arm,files):
    warm,_,_ = table.study.train(files)
    post = table.finish(arm,warm,files)
    empty = table.study.skill.Policy(warm.stride)
    return {role:(role,m) for role,m in zip(ROLES,(post,post,warm,empty,None))}


class Feedback:
    def __init__(self,model):
        self.model = model

    def step(self,q,ref,goal,velocity,remaining):
        return self.model.read(goal,velocity,remaining),None


class Player:
    def __init__(self,arm,limits,factor,configuration):
        self.role,policy = configuration
        self.model = deepcopy(policy)
        self.controller = actor.Player(arm,limits,'steer',factor,0.)
        self.stride,self.lo,self.hi = limits[:,:5]
        self.ref = None
        if self.model is not None:
            np.testing.assert_allclose(self.model.stride,self.stride,rtol=0.,atol=1.e-15)
            self.controller.servo = Feedback(self.model)

    def step(self,x,q):
        if self.ref is None:
            self.ref = np.array(q)
        if self.model is not None:
            self.model.observe(q,self.ref,self.role in ('online','cold'))
        u = self.controller.step(x,q,self.ref)
        if self.model is not None:
            self.model.record(u)
        self.ref = np.clip(self.ref+self.stride*u,self.lo,self.hi)
        return u


def run(slot):
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    from scripts.experimental import tt1065_rotary_transfer as body,tt1063_bounce_replay as audit
    from scripts.experimental import tt1060_bounce_world as physics,tt1091_simultaneous_contact as check
    begin = process_time()
    meta = optical.ROOT/'checks.json'
    assert _read(meta)['pins'][str(optical.DATA)]==digest(optical.DATA)
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,optical.DATA,meta,
            Path('scripts/experimental/tt29_fast_camera.cpp'),Path('scripts/experimental/tt29_fast_camera.py')}
    files.update(Path(m.__file__) for m in (job,actor,actor.motor,response,prior,prior.table,table,table.study,
        table.study.skill,table.study.practice,body,audit,physics,check,w,w.old,w.job,w.world,w.old.fit.sim,
        optical,w.venue,w.detector))
    arm = body.Arm()
    estimates = models(arm,files)
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows = []
    settings = PROFILES[slot%2]
    with patch.object(w.old,'ANGLES',prior.table.ANGLES),w.old.scene(0):
        guard = audit.audit_cad()
        worlds = [w.world.WristWorld(view='wrist',physics=settings) for _ in range(2)]
    a,b = worlds
    w.old.fit.sim.check(guard.model,0.)
    with (closing(a),closing(b),patch.object(w.venue,'BALL_ORANGE',w.WHITE),
          patch.object(w.world,'_sight',w.detector.automatic),patch.object(job,'Player',Player)):
        for world in worlds:
            w.job.verify_camera(world.arena.model,guard,settings)
        for seed in (31941400+2*slot,31941401+2*slot):
            group = {}
            for role in ROLES:
                r = job.play(a,arm,factor,seed,estimates[role],np.eye(5))
                b.reset(seed)
                witness = check.Simultaneous(b.arena,guard)
                witness.geometry()
                with patch.object(b.arena,'_contacts',witness.watch):
                    b.reissue(r['trial'])
                if witness.nearest is not None and witness.nearest[2]<=0:
                    assert witness.samples==round(r['trial']['time']/b.arena.model.opt.timestep)+1
                    proof = dict(invalid='clearance',nearest=witness.nearest,blade_gripper_m=witness.blade_gap,
                                 samples=witness.samples,verified=[])
                else:
                    proof = witness.check(r['trial'])
                assert proof['blade_gripper_m']>0
                group[role] = dict(**r,proof=proof)
                print(slot,seed,role,r['trial']['ticks'],r['trial']['score'],flush=True)
            rows.append(group)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,factor=factor,n=n,slot=slot,settings=settings,
          cpu=process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

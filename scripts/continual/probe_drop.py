"""CL393. Query a table memory for an immediate wrist-camera transfer test."""
from contextlib import closing
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import sys
import os
import numpy as np
from . import lesson_drop as prior,live_probe_recall as study
from .lesson_drop import actor,w,optical,response,_read,_write,digest

ROOT = Path('artifacts/cl393_probe_drop')
ROLES = ('empty','carry','short','cross','exact')
PROFILES = (dict(gravity=.925,mass=1.12,paddle_mass=1.13,drag=1.16,gain=.96,friction=.82,damping=.71,delay_steps=1),
            dict(gravity=1.065,mass=.94,paddle_mass=1.21,drag=.87,gain=.915,friction=1.19,damping=1.49,delay_steps=2))


def maps(panel,files):
    path = study.ROOT/'results.json'
    info = _read(path)
    assert info['passed']
    files.add(path)
    def acquire(k):
        path = study.ROOT/f'live-{k}.json.gz'
        assert info['pins'][str(path)]==digest(path)
        files.add(path)
        g = _read(path)['games'][0]
        p = g['points'][0]
        q = np.stack([x[2] for x in p['obs'][:33]])
        observed = np.rint(q/study.memory.source.probe.COUNT).astype(int)
        model = study.memory.controllers(files)['soft']
        short = model.read(observed[:5],'short')
        full = model.read(observed,'soft')
        np.testing.assert_array_equal(g['requests'][0]['transform'],full)
        return full,short
    full,short = acquire(panel)
    truth = study.trial.job.interface((1,-1)[panel])
    return dict(empty=np.eye(5),carry=full,short=short,cross=acquire(1-panel)[0],exact=truth)


class Player:
    def __init__(self,arm,limits,factor,matrix):
        self.controller = actor.Player(arm,limits,'steer',factor,0.)
        self.m = matrix
        self.inverse = np.linalg.inv(matrix)
        self.stride,self.lo,self.hi = limits[:,:5]
        self.ref = None

    def step(self,x,q):
        if self.ref is None:
            self.ref = np.array(q)
        u = self.controller.step(x,q,self.ref)
        sent = np.clip(self.inverse@u,-.8,.8)
        self.ref = np.clip(self.ref+self.stride*np.clip(self.m@sent,-.8,.8),self.lo,self.hi)
        return sent


def play(a,arm,factor,seed,estimate,actual):
    a.reset(seed)
    player = Player(arm,np.asarray(a.limits),factor,estimate)
    history = []
    for _ in range(actor.CAP):
        start = perf_counter_ns()
        x,q,_ = a.observe()
        before = perf_counter_ns()
        sent = player.step(x,q[:5])
        stop = perf_counter_ns()
        history.append([None if x is None else x.tolist(),q[:5].tolist(),sent.tolist(),stop-start,stop-before])
        if a.step(np.r_[np.clip(actual@sent,-.8,.8),0.]):
            break
    return dict(history=history,trial=a.record(),limits=np.asarray(a.limits).tolist())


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
    files.update(Path(m.__file__) for m in (actor,actor.motor,response,prior,prior.table,study,study.trial.job,
        study.memory,study.memory.agent,study.memory.agent.base,study.memory.source.probe,body,audit,physics,check,
        w,w.old,w.job,w.world,w.old.fit.sim,optical,w.venue,w.detector))
    arm = body.Arm()
    estimates = maps(slot//2,files)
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
          patch.object(w.world,'_sight',w.detector.automatic)):
        for world in worlds:
            w.job.verify_camera(world.arena.model,guard,settings)
        for seed in (31893000+2*slot,31893001+2*slot):
            group = {}
            for role in ROLES:
                r = play(a,arm,factor,seed,estimates[role],estimates['exact'])
                b.reset(seed)
                witness = check.Simultaneous(b.arena,guard)
                witness.geometry()
                with patch.object(b.arena,'_contacts',witness.watch):
                    b.reissue(r['trial'])
                proof = witness.check(r['trial'])
                assert proof['blade_gripper_m']>0
                group[role] = dict(**r,proof=proof)
                print(slot,seed,role,r['trial']['ticks'],r['trial']['score'],flush=True)
            rows.append(group)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,factor=factor,n=n,slot=slot,settings=settings,
          cpu=process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

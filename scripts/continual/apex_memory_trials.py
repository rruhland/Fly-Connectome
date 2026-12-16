"""CL317. New dynamics, wrist-only. Same scoring and renderer as CL316."""
from contextlib import closing
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import sys
import os
import numpy as np
from . import apex_memory as actor,visible_returns_trials as job
from .visible_returns_trials import response,prior,w,table,optical,_read,_write,digest

ROOT = Path('artifacts/cl317_apex_memory')
PROFILES = [dict(gravity=.94,mass=1.10,paddle_mass=1.18,gain=.97,drag=1.1,damping=.68,delay_steps=1),
            dict(gravity=1.06,mass=.95,paddle_mass=1.22,gain=.92,drag=.9,damping=1.55,delay_steps=2)]


def play(a,arm,role,factor,offset,seed):
    a.reset(seed)
    player = actor.Player(arm,np.asarray(a.limits),role,factor,offset)
    history = []
    for _ in range(actor.CAP):
        start = perf_counter_ns()
        x,q,ref = a.observe()
        before = perf_counter_ns()
        u = player.step(x,q[:5],ref[:5])
        stop = perf_counter_ns()
        history.append([None if x is None else x.tolist(),q[:5].tolist(),ref[:5].tolist(),
                        player.deadline,player.writes,stop-start,stop-before])
        if a.step(np.r_[u,0.]):
            break
    return dict(role=role,history=history,trial=a.record(),limits=np.asarray(a.limits).tolist(),
                feedback=player.feedback.events)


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
    files.update(Path(m.__file__) for m in (actor,actor.base,actor.base.motor,response,prior,prior.skill,
        job,body,audit,physics,check,w,w.old,w.job,w.world,w.old.fit.sim,table,optical,w.venue,w.detector))
    arm = body.Arm()
    offset = prior.learn(arm,slot)[0]['all']
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows = []
    seed = 31817000+slot
    settings = PROFILES[slot%2]
    with patch.object(w.old,'ANGLES',table.ANGLES),w.old.scene(slot):
        guard = audit.audit_cad()
        worlds = [w.world.WristWorld(view='wrist',physics=settings) for _ in range(2)]
    a,b = worlds
    w.old.fit.sim.check(guard.model,table.ANGLES[slot]/.06)
    with (closing(a),closing(b),patch.object(w.venue,'BALL_ORANGE',w.WHITE),
          patch.object(w.world,'_sight',w.detector.automatic)):
        for world in worlds:
            w.job.verify_camera(world.arena.model,guard,settings)
        for role in actor.ROLES:
            r = play(a,arm,role,factor,offset,seed)
            b.reset(seed)
            witness = check.Simultaneous(b.arena,guard)
            witness.geometry()
            with patch.object(b.arena,'_contacts',witness.watch):
                b.reissue(r['trial'])
            proof = witness.check(r['trial'])
            assert proof['blade_gripper_m']>0
            rows.append(dict(**r,proof=proof))
            print(slot,role,r['trial']['ticks'],r['trial']['score'],flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,factor=factor,n=n,offset=offset,
          cpu=process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

"""CL315. Fresh gripper RGB releases, motor shared with unassisted games."""
from contextlib import closing
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import sys
import os
import numpy as np
from . import drop_velocity as skill, impulse_direction_trials as prior
from .impulse_direction_trials import w,table,optical,_read,_write,digest

ROOT = Path('artifacts/cl315_drop_velocity')


def play(a,arm,role,rise,factor,offset,seed):
    a.reset(seed)
    actor = skill.Drop(arm,np.asarray(a.limits),role,rise,factor,offset)
    history = []
    for tick in range(36):
        start = perf_counter_ns()
        if tick<skill.SENSE:
            x,q,ref = a.observe()
        else:
            x,q,ref = None,a.arena.joints,a.arena.data.ctrl[a._axes]
        before = perf_counter_ns()
        u = actor.step(x,q[:5],ref[:5])
        stop = perf_counter_ns()
        history.append([None if x is None else x.tolist(),q[:5].tolist(),ref[:5].tolist(),stop-start,stop-before])
        if a.step(np.r_[u,0.]):
            break
    return dict(role=role,rise=rise,history=history,trial=a.record(),deadline=actor.deadline)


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
    files.update(Path(m.__file__) for m in (skill,skill.control,prior,prior.skill,body,audit,physics,check,w,
        w.old,w.job,w.world,w.old.fit.sim,table,optical,w.venue,w.detector))
    arm = body.Arm()
    offset = prior.learn(arm,slot)[0]['all']
    with np.load(optical.DATA) as z:
        factor,n = skill.learn(z)
    rows = []
    for profile,settings in enumerate(w.PROFILES):
        seed = 31815000+slot*2+profile
        with patch.object(w.old,'ANGLES',table.ANGLES),w.old.scene(slot):
            guard = audit.audit_cad()
            worlds = [w.world.WristWorld(view='wrist',physics=settings) for _ in range(2)]
        a,b = worlds
        w.old.fit.sim.check(guard.model,table.ANGLES[slot]/.06)
        with (closing(a),closing(b),patch.object(w.venue,'BALL_ORANGE',w.WHITE),
              patch.object(w.world,'_sight',w.detector.automatic)):
            for world in worlds:
                w.job.verify_camera(world.arena.model,guard,settings)
            for role in skill.ROLES:
                for rise in skill.RISES:
                    r = play(a,arm,role,rise,factor,offset,seed)
                    b.reset(seed)
                    witness = check.Simultaneous(b.arena,guard)
                    witness.geometry()
                    with patch.object(b.arena,'_contacts',witness.watch):
                        b.reissue(r['trial'])
                    proof = witness.check(r['trial'])
                    assert proof['blade_gripper_m']>0
                    rows.append(dict(**r,profile=profile,proof=proof))
            print(slot,profile,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,factor=factor,n=n,offset=offset,
          limits=np.asarray(a.limits).tolist(),cpu=process_time()-begin,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

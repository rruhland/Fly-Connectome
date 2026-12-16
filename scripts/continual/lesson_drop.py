"""CL372. Change task after one stroke, with a new release and new physics."""
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import lesson_repeat as table,single_lesson as lesson,visible_returns_trials as job
from .visible_returns_trials import actor,w,optical,response,_read,_write,digest

ROOT = Path('artifacts/cl372_lesson_drop')
PROFILES = (dict(gravity=.935,mass=1.09,paddle_mass=1.17,drag=1.14,gain=.95,damping=.74,delay_steps=1),
            dict(gravity=1.055,mass=.925,paddle_mass=1.23,drag=.89,gain=.93,damping=1.42,delay_steps=2))
ROLES = ('zero','wrist','direction','geometry','sign')


def offsets(note):
    # CL316 subtracts a rest-angle estimate. CL370 adds the command change.
    lateral = note['error'][0] if note['error'] is not None else 0.
    return dict(zero=0.,wrist=-.075*note['z'][9],direction=float(-.065*np.sign(lateral)),
                geometry=note['angle'],sign=float(.12*np.sign(note['angle'])))


def donors(arm,slot,files):
    mount = slot//2+1
    path = table.ROOT/f'live-{mount}.json.gz'
    shift = lesson.data.trial.old.load_shift()
    files.update((lesson.data.trial.old.forecast.optics.gap.DATA,path,lesson.BANK,table.actor.BANK))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    player = table.actor.Player(arm,'imitate')
    matrix = np.array(_read(lesson.BANK)['matrix'])
    for won in (False,True):
        r = [r for r in d['rows'] if r['hit'] and bool(r['side'])==won][slot%2]
        note = lesson.lesson(player,shift,matrix,r)
        yield dict(id=r['id'],won=won,note=note,seed=31872000+2*slot+int(won),offsets=offsets(note))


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
    files.update(Path(m.__file__) for m in (actor,actor.motor,response,lesson,lesson.geometry,lesson.data,
        lesson.data.optical,lesson.data.optical.sensor,lesson.data.trial,lesson.data.trial.old,table.actor,
        job,body,audit,physics,check,w,w.old,w.job,w.world,w.old.fit.sim,table,optical,w.venue,w.detector))
    arm = body.Arm()
    inputs = list(donors(arm,slot,files))
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows = []
    settings = PROFILES[slot%2]
    mount = slot//2+1
    with patch.object(w.old,'ANGLES',table.ANGLES),w.old.scene(mount):
        guard = audit.audit_cad()
        worlds = [w.world.WristWorld(view='wrist',physics=settings) for _ in range(2)]
    a,b = worlds
    w.old.fit.sim.check(guard.model,table.ANGLES[mount]/.06)
    with (closing(a),closing(b),patch.object(w.venue,'BALL_ORANGE',w.WHITE),
          patch.object(w.world,'_sight',w.detector.automatic)):
        for world in worlds:
            w.job.verify_camera(world.arena.model,guard,settings)
        for source in inputs:
            group = []
            for role in ROLES:
                r = job.play(a,arm,'steer',factor,source['offsets'][role],source['seed'])
                b.reset(source['seed'])
                witness = check.Simultaneous(b.arena,guard)
                witness.geometry()
                with patch.object(b.arena,'_contacts',witness.watch):
                    b.reissue(r['trial'])
                proof = witness.check(r['trial'])
                assert proof['blade_gripper_m']>0
                group.append(dict(**r,proof=proof,control=role))
                print(slot,source['id'],role,r['trial']['ticks'],r['trial']['score'],flush=True)
            rows.append(dict(donor=source,trials=group))
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,factor=factor,n=n,slot=slot,settings=settings,
          cpu=process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

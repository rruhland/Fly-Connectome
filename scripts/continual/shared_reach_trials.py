"""CL300. Six-step physical reaching tests in two SO101 scenes."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from time import process_time,perf_counter_ns
import os
import sys
from unittest.mock import patch
import numpy as np
from . import shared_reach as skill

ROOT = Path('artifacts/cl300_shared_reach')


def drive(read,advance,goal,stride,role,prior,commands=None):
    actor = skill.Motor(role,prior,stride) if commands is None else None
    q,ref = read()
    path,refs,u,ns = [q],[ref],[],[]
    for tick in range(skill.MAX_H):
        if commands is None:
            start = perf_counter_ns()
            rate = actor.step(q,ref,goal,skill.MAX_H-tick)
            ns.append(perf_counter_ns()-start)
        else:
            rate = np.asarray(commands[tick][:5])
        assert np.isfinite(rate).all() and abs(rate).max()<=.800000001
        u.append(rate)
        advance(np.r_[rate,0.])
        q,ref = read()
        path.append(q)
        refs.append(ref)
    return dict(q=np.array(path).tolist(),ref=np.array(refs).tolist(),u=np.array(u).tolist(),ns=ns,
                labels=actor.labels if actor else 0)


def compare(reset,advance,arena,axes,stride,goal,priors,source=None):
    def read():
        return skill.encode(arena.joints[:5]),arena.data.ctrl[axes].copy()[:5]
    if source is not None:
        reset()
        expected,commands = source
        actual = drive(read,advance,goal,stride,None,None,commands)
        np.testing.assert_array_equal(actual['q'],expected)
    trials = {}
    for role in skill.ROLES:
        reset()
        trials[role] = drive(read,advance,goal,stride,role,priors[role=='shuffled'])
    for t in trials.values():
        for key in ('q','ref'):
            assert t[key][0]==trials['online'][key][0]
    return trials


def table(files,priors,training):
    from scripts.experimental import tt2310_rapid_practice as train,tt1432_long_cut as long
    from . import drive_surface_trials as t
    files.update(Path(m.__file__) for m in (train,long,t,t.source,t.access,t.timing,t.timing.stand))
    files.add(t.ROOT/'setting-0.json')
    rows = t._read(t.ROOT/'setting-0.json')['rows']
    cases = list(t.source.inputs(files))
    assert not set(r['launch'] for r in rows)&set(training)
    a,b,sim,stock,g = t.access.setup(train,min(os.sched_getaffinity(0)),np.zeros(3))
    out = []
    with closing(a),closing(stock),train.L.P.S.C.NEAR.local.partner.enabled([]),train.L.P.T.course(a):
        for panel in range(3):
            selected = [(p,s,r,x) for (p,s,r,_,_),x in zip(cases,rows,strict=True) if p==panel][:4]
            for p,s,r,x in selected:
                assert x['launch']==r['launch'] and x['panel']==p
                goal = np.array(x['q'][0][-1])
                def reset():
                    t.access.relocate(a,s,b,long,np.zeros(3))
                    assert not g.violations(a.data,update=False)
                def advance(u):
                    _,_,ended,cap,_ = a.exchange(u,np.zeros(5))
                    assert not (ended or cap)
                for scene,gain in (('table',1.),('weak',.80)):
                    src = (x['q'][0],x['u'][0]) if gain==1. else None
                    live = SimpleNamespace(model=a.model,axes=sim.axes)
                    force = a.model.actuator_forcerange[sim.axes[:5]].copy()
                    with t.timing.scale(live,gain):
                        np.testing.assert_array_equal(a.model.actuator_forcerange[sim.axes[:5]],gain*force)
                        trials = compare(reset,advance,a,sim.axes,b.limits[0,:5],goal,priors,src)
                    out.append(dict(scene=scene,panel=p,index=x['launch'],goal=goal.tolist(),
                                    stride=b.limits[0,:5].tolist(),trials=trials))
    assert len(out)==24
    return out


def wrist(files,priors):
    from . import color_drop as w
    from scripts.experimental import tt1060_bounce_world as physics
    files.update(Path(m.__file__) for m in (w,w.world,w.old,w.job,physics,w.venue))
    out = []
    for idx in w.IDS:
        p,pos,slot,profile = w.setup(idx)
        path = w.ROOT/f'{idx}-six.json.gz'
        files.add(path)
        example = w._read(path)
        expected = skill.encode([v[0][:5] for v in example['history'][:7]])
        goal = expected[-1]
        with patch.object(w.old,'ANGLES',w.job.CATALOGS[p].TOOLS),w.old.scene(slot):
            m = w.world.WristWorld(view='wrist',physics=profile)
        with closing(m),patch.object(w.venue,'BALL_ORANGE',w.WHITE):
            def reset():
                m.reset(w.SEED+idx)
            def advance(u):
                end = m.step(u)
                assert not end and len(m.arena.events)==1
            stride = np.asarray(m.limits)[0,:5]
            trials = compare(reset,advance,m.arena,m._axes,stride,goal,priors,
                             (expected,example['trial']['actions']))
            out.append(dict(scene='wrist',panel=p,index=idx,goal=goal.tolist(),stride=stride.tolist(),trials=trials))
    return out


def run():
    sys.setrecursionlimit(6000)
    from . import drive_observer_score as obs
    from scripts.experimental import tt29_rally_physics as physics,tt4_arena
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (skill,obs,obs.practice,physics,tt4_arena))
    data,_ = obs.load(files)
    priors = [skill.fit(data['q'][:,0],data['ref'],k) for k in (False,True)]
    rows = table(files,priors,data['launch'])
    rows.extend(wrist(files,priors))
    obs._write(ROOT/'trials.json.gz',dict(rows=rows,cpu=process_time()-start,
               pins={str(f.resolve().relative_to(Path.cwd())):obs.digest(f) for f in files}))


if __name__=='__main__':
    run()

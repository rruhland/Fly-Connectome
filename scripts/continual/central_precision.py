"""CL106. Repeat only the shard with roundoff in public ball events."""
from pathlib import Path
import os
import sys
from unittest.mock import patch
import numpy as np
from . import central_recovery as job
from .central_recovery import ROOT,LEAD,_read,_write,digest

exact = job.prepare
errors = []


def compare(observed,expected):
    """Require exact event structure, labels, steps and clock. Check all vectors."""
    diff = {}
    for a,b in zip(observed,expected,strict=True):
        assert set(a)==set(b)
        for k,v in b.items():
            if isinstance(v,list):
                np.testing.assert_allclose(a[k],v,rtol=0,atol=1.e-9)
                diff[k] = max(diff.get(k,0.),float(np.max(abs(np.asarray(a[k])-v))))
            else:
                assert a[k]==v
    return diff


def recover(world,m,p,k,w,goal,long):
    try:
        result = exact(world,m,p,k,w,goal,long)
    except AssertionError:
        prev,now = p['windows'][k-1:k+1]
        begin,stop = prev['outgoing'][0][0],now['t']-LEAD
        assert prev['t']+len(prev['ticks'])==begin<stop
        # Repeat the entire prefix independently and compare every event field.
        world.launch(p['shot'],card=p['card'])
        world.partner.reset(seed=p['card']['seed'])
        def reference():
            return world.data.ctrl[world._arm_ids[1][2]].copy()
        for t,u in enumerate(np.array(p['actions'])[:stop]):
            if t==begin:
                initial = reference()
            if t>=begin:
                u = job.command(reference(),m.limits[0],goal)
            last = world.joints.copy()
            _,_,end,cap_end,_ = world.exchange(u,w.W.motor.MP.FAR_COMMAND)
            assert not cap_end and not end
        expect = [v for v in p['events'] if v['step']<=stop]
        assert w.digest_json(world.events)!=w.digest_json(expect)
        errors.append(dict(launch=p['card']['id'],leg=int(k),peak=compare(world.events,expect)))
        args = np.zeros_like(m.actor.gain),world.joints,last,reference(),m.limits[0]
        result = long.P.cache._Cut.capture(world,args),initial,stop-begin
    return result


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut,tt1188_switch_witness,tt2260_low_after_high
    path = ROOT/'trial-1-3.json'
    assert not path.exists()
    with patch.object(job,'prepare',recover):
        job.run(1,3,min(os.sched_getaffinity(0)))
    meta = _read(path)
    meta['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(Path(__file__))
    meta['event_differences'] = errors
    _write(path,meta)
    print(errors)

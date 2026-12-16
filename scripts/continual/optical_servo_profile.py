"""Replay four CL311 arrivals and isolate simulation rendering in the control loop."""
import os
from pathlib import Path
from time import perf_counter_ns,process_time
from unittest.mock import patch
import numpy as np
from . import optical_servo as job, optical_servo_score as audit
from .optical_servo import ROOT,digest,_read,_write


def run():
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt1065_rotary_transfer as body
    start = process_time()
    source = ROOT/'live-1.json.gz'
    files = {Path(__file__),Path(audit.__file__),source}
    data = _read(source)
    assert all(digest(k)==v for k,v in data['pins'].items())
    core = sorted(os.sched_getaffinity(0))[0]
    os.sched_setaffinity(0,{core})
    stand = job.cap.opening.live.base.stand
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    player = job.Player(body.Arm())
    records = []
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        job.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        render = []
        step = roi.StockObserver.step
        def observe(self,t,*args):
            render.append(0)
            return step(self,t,*args)
        def measure(fn):
            def call(*args,**kwargs):
                before = perf_counter_ns()
                frames = fn(*args,**kwargs)
                render[-1] += perf_counter_ns()-before
                return frames
            return call
        camera = type(res[0])
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]), \
             patch.object(roi.StockObserver,'step',observe),patch.object(roi.ROI.Camera,'crop',measure(roi.ROI.Camera.crop)), \
             patch.object(camera,'capture',measure(camera.capture)):
            for group,_,g in job.capture.games(files):
                if group!=1:
                    continue
                p = next((p for p in g['points'] if len(p['windows'])>=2),None)
                if p is None:
                    continue
                render.clear()
                r = data['rows'][len(records)]
                result = job.play(a,res,live,roi,p,player,data['level'],ready,r['sign'])
                for key,v in result.items():
                    if key not in ('ns','cue_ns'):
                        np.testing.assert_equal(r[key],v,err_msg=key)
                assert len(render)==r['cue']+len(r['ns'])
                records.append(dict(launch=r['launch'],render=render[r['cue']:],ns=result['ns']))
                if len(records)==4:
                    break
    assert len(records)==4
    _write(ROOT/'profile.json',dict(records=records,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def report():
    d = _read(ROOT/'profile.json')
    assert all(digest(k)==v for k,v in d['pins'].items())
    elapsed = np.array([v[0] for r in d['records'] for v in r['ns']])
    render = np.array([v for r in d['records'] for v in r['render']])
    assert (elapsed>=render).all()
    return dict(cpu=d['cpu'],loop=audit.latency(elapsed),render=audit.latency(render[render>0]),
                remainder=audit.latency(elapsed-render))


if __name__=='__main__':
    run()
    print(report())

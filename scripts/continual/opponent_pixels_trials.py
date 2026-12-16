"""CL323. Match historic native transitions and audit available stereo images."""
from pathlib import Path
import os
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch
import numpy as np
from . import low_notice as cue,opponent_pixels as eye
from .low_notice import cap,capture,digest,_read,_write

ROOT = Path('artifacts/cl323_opponent_pixels')


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    stand = cap.opening.live.base.stand
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/experimental/tt546_roi_pixels.cpp')}
    files.update(Path(v.__file__) for v in (eye,stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,cap,cap.opening,capture))
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        camera,rig,*_ = res
        original = a.exchange
        def tap(*args,**kwargs):
            nonlocal tick
            if tick<max(paid):
                cam = sensor.camera
                old = len(cam.rows)
                _,x,*_ = sensor.step(tick,camera,a.joints.copy())
                if len(cam.rows)>old and any(0<r-tick<=6 for r in paid):
                    cropped = cam.last_cropped
                    cropped_mask = eye.read(cam.last_frame)
                    before = perf_counter_ns()
                    stereo = camera.capture()
                    captured = perf_counter_ns()
                    full = eye.read(stereo)
                    for pixels in full:
                        eye.moments(pixels)
                    stop = perf_counter_ns()
                    records.append(dict(t=tick,cropped=cropped,roi=cropped_mask,full=full,
                                  capture=captured-before,read=stop-captured))
                if any(0<r-tick<=6 for r in paid):
                    ball[tick] = None if x is None else x.tolist()
            tick += 1
            return original(*args,**kwargs)
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]),patch.object(a,'exchange',tap):
            for i,(panel,path,g) in enumerate(capture.games(files)):
                if i%4!=slot:
                    continue
                for p in g['points']:
                    paid = {p['credit'][k-1]['t']+1:k for k in range(1,len(p['windows']))}
                    if not paid:
                        continue
                    sensor = roi.observer(rig,a.control_dt,False,camera)
                    tick,records,ball = 0,[],{}
                    w.replay(a,p,p['opening_count'])
                    for receipt,k in paid.items():
                        seq = [r for r in records if 0<receipt-r['t']<=6]
                        assert len(seq)==3
                        history = {t:x for t,x,*_ in p['windows'][k-1]['anticipation']}
                        for t in range(receipt-6,receipt):
                            np.testing.assert_allclose(ball[t],history[t],atol=1e-10,rtol=0.)
                        rows.append(dict(panel=panel,launch=p['card']['id'],leg=k,receipt=receipt,seq=seq))
                print(slot,i,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

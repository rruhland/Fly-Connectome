"""CL574. Re-render the same historical movement on five native arrivals."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import contact_retest as prior, rebound_authority as timing
from .contact_retest import worker,cuts,digest,teacher

ROOT = Path('artifacts/cl574_shifted_vision')
IDS = (5586,11479,10556,7223,3489)


def read(seq):
    signal = timing.reversal(seq)
    if signal is None:
        return None
    t = signal[0]+1
    def forecast(i):
        if i>=len(seq) or seq[i] is None:
            return None
        x = seq[i]
        return timing.cam.flight(x,True)[0] if x[4]<-.85 and x[1]>timing.cam.PLANE else None
    pred = forecast(t)
    if pred is None:
        return None
    z = float(pred[1])
    if pred[2]*60>=8:
        t += 2
        pred = forecast(t)
    if pred is None:
        return None
    return dict(read=t,height=float(pred[1]),initial=z)


def source(uid,files):
    history = cuts.live.ROOT/'online/live-0.json.gz'
    files.add(history)
    game, = [g for g in worker._read(history)['games'] if g['points'][0]['card']['id']==uid]
    for k in range(4):
        path = prior.ROOT/f'case-{k}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        for item in data['rows']:
            if item['id']==uid:
                assert not all(item['nominal']['confirm'])
                return game['points'][0],game['requests'][-1]['tick'],item['nominal']
    raise KeyError(uid)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt2217_bounce_precision as ball
    from . import unassisted as game
    core = sorted(os.sched_getaffinity(0))[slot%4]
    os.sched_setaffinity(0,{core})
    start = process_time()
    stand = game.cap.opening.live.base.stand
    files = {Path(__file__),ROOT/'PROTOCOL.md',env.S.C.NEAR.source.PLAN,
        Path(ball.H.native.__file__).with_suffix('.cpp'),Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (prior,teacher,cuts,timing,timing.cam,stand,w,w.N,w.W,far,
        env,roi,roi.ROI,roi.V,env.S.C,env.S.V,ball,ball.H,ball.H.native,game,game.cap.opening))
    uid = IDS[slot]
    p,cue,record = source(uid,files)
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        game.cap.opening.geometry(a.model,'stock')
        camera,rig,*_ = res
        a.max_steps = 1000000
        flight = ball.H.native.NativeBallFlight(a)
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for dz,expected in zip(teacher.CHECKS,record['confirm'],strict=True):
                a.launch(p['shot'],card=p['card'])
                a.partner.reset(seed=p['card']['seed'])
                if dz==0:
                    initial = roi.observer(rig,a.control_dt,False,camera)
                for t,u in enumerate(p['actions'][:cue]):
                    if dz==0:
                        initial.step(t,camera,a.joints.copy())
                    a.exchange(np.array(u),env.S.MP.FAR_COMMAND)
                q = a.joints.copy()
                np.testing.assert_array_equal(q[:5],p['obs'][cue][2])
                if dz==0:
                    x = initial.step(cue,camera,q)[1]
                    np.testing.assert_array_equal(x,p['obs'][cue][1])
                memo = {id(z):z for z in (camera,rig,initial.camera.native)}
                memo.update({id(z):z.copy() for z in (initial.K,initial.K_odd)})
                sensor = deepcopy(initial,memo)
                seq = [x.tolist()]
                a.ball[2] += dz
                truth = ball.predict(flight,np.r_[a.ball,a.velocity,a.spin])
                first = len(a.events)
                for j in range(120):
                    if j and j<40:
                        f = sensor.step(cue+j,camera,a.joints.copy())[1]
                        seq.append(f.tolist() if f is not None else None)
                    cmd = record['commands'][j] if j<len(record['commands']) else np.zeros(5)
                    _,_,end,limit,_ = a.exchange(np.r_[cmd,0.],env.S.MP.FAR_COMMAND)
                    paid = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[first:])
                    if end or limit or paid:
                        break
                assert paid==expected,(uid,dz,paid,expected)
                contact = next((e['time']*60-cue for e in a.events[first:]
                                if e['kind']=='contact' and e['side']==1),None)
                print(uid,dz,paid,contact,truth[1],read(seq),flush=True)
                rows.append(dict(dz=dz,paid=paid,contact=contact,truth=truth.tolist(),seq=seq))
    worker._write(ROOT/f'case-{slot}.json.gz',dict(id=uid,rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

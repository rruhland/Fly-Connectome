"""CL262. Each independent session renders and executes the selected actions in order."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import surface_witness as witness,surface_memory as policy
from .surface_witness import cap,capture,motor,LEVELS,digest,_read,_write

ROOT = Path('artifacts/cl262_surface_memory')


def play(a,res,live,roi,point,player,arm,memory,level,ready):
    camera,rig,stride,lo,hi = res
    a.launch(point['shot'],card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    table = a.model.geom('table')
    assert table.solref[1]==-LEVELS['regular']
    hist_tick,stored = cap.index(point,1)
    ref = np.array(ready)
    track = []
    cue = None
    try:
        for t in range(hist_tick+150):
            q = a.joints.copy()
            _,x,*_ = sensor.step(t,camera,q)
            if cue is None and t>point['credit'][0]['t'] and x is not None and x[4]<-.85 and x[1]<=.15:
                cue = t
                assert cue==hist_tick and point['credit'][0]['legal']
                np.testing.assert_array_equal(x,stored['x'])
                np.testing.assert_allclose(np.r_[q,ref],np.r_[stored['q'],stored['ref']],atol=1.e-10,rtol=0.)
                h = dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
                f,d = policy.forecast(player,h)
                estimate,active = memory.read()
                tape,j = policy.action(player,arm,h,f+d@estimate,active)
                assert abs(tape).max()<=.8
                table.solref[1] = -level
                begin = len(a.events)
            if cue is None:
                assert t<hist_tick
                u = np.array(point['actions'][t])
                ref = np.clip(ref+stride*u,lo,hi)
            else:
                i = t-cue
                track.append(None if x is None else x.tolist())
                u = np.r_[tape[i],0.] if i<len(tape) else np.zeros(6)
            _,_,done,caplimit,_ = a.exchange(u,live.S.MP.FAR_COMMAND)
            assert not caplimit
            if cue is not None:
                events = a.events[begin:]
                won = any(e['kind']=='legal_return' and e['side']==1 for e in events)
                if won or done:
                    break
            assert not done
        else:
            raise RuntimeError('unresolved award')
    finally:
        table.solref[1] = -LEVELS['regular']
    contact = next((e for e in events if e['kind']=='contact' and e['side']==1),None)
    label = motor.cam.measurement(track)
    prior = memory.n
    if label is not None:
        index,target = label
        assert not contact or cue+index<60*contact['time']
        memory.write(d,target-f)
    return dict(launch=point['card']['id'],cue=cue,h=h,prior=prior,estimate=estimate.tolist(),active=active,
                tape=tape.tolist(),source=j,hit=contact is not None,won=won,events=events,track=track)


def run(panel):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(5000)
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,body.MODEL,live.S.C.NEAR.source.PLAN}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,far,live,roi,roi.ROI,live.S.C,live.S.V,body,cap,capture,
                 policy,policy.control,policy.prior,motor,motor.prior,motor.cam,motor.path))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    rows = []
    player = motor.Motor(False)
    memory = policy.Memory()
    arm = body.Arm()
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for group,_,g in capture.games(files):
                if group!=panel:
                    continue
                p = next((p for p in g['points'] if len(p['windows'])>=2),None)
                if p is not None:
                    r = play(a,res,live,roi,p,player,arm,memory,LEVELS['muted'],ready)
                    rows.append(r)
                    print(panel,len(rows),r['launch'],r['prior'],r['active'],r['won'],flush=True)
    assert len(rows)==[15,13][panel]
    _write(ROOT/f'live-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

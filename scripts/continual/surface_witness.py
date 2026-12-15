"""CL260. Verify the severe surface change with full native scored exchanges."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import table_surface_trials as job
from .table_surface_trials import _write,_read,digest,cap,capture,rebound,motor,LEVELS

ROOT = Path('artifacts/cl260_surface_witness')


def phase(arena,physics):
    fly = physics.BallFlight(arena)
    m,d = fly.model,fly.data
    ratios = {}
    for name,level in LEVELS.items():
        m.geom('table').solref[1] = -level
        values = []
        for i in range(32):
            physics.mujoco.mj_resetData(m,d)
            d.qpos[:3] = [0.,.5,physics.TABLE_TOP+3.*m.opt.timestep*(i+.5)/32]
            d.qvel[:3] = (0.,3.,-3.)
            touched = False
            for _ in range(35):
                physics.mujoco.mj_step(m,d)
                if touched and not d.ncon:
                    values.append(float(d.qvel[2]/3.))
                    break
                touched |= bool(d.ncon)
        assert len(values)==32
        ratios[name] = values
    return dict(dt=float(m.opt.timestep),ratios=ratios)


def collect(a,res,live,roi,p,player,entry,delta):
    camera,rig,*_ = res
    w = p['windows'][1]
    cue,h = cap.index(p,1)
    trial = entry['muted']
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    table = a.model.geom('table')
    assert table.solref[1]==-LEVELS['regular']
    track = []
    frame = trial['frame']
    actions = []
    try:
        for t in range(cue+150):
            q = a.joints.copy()
            _,x,*_ = sensor.step(t,camera,q)
            i = t-cue
            if i<0:
                u = p['actions'][t]
            else:
                if i==0:
                    np.testing.assert_array_equal(x,h['x'])
                    np.testing.assert_allclose(q,h['q'],atol=1.e-10,rtol=0.)
                    table.solref[1] = -LEVELS['muted']
                    tape,src,_,_ = rebound.action(player,h,delta)
                    assert src==trial['ids'][1]
                    begin = len(a.events)
                if i==frame:
                    pos = np.r_[a.ball[:3],a.data.qvel[a._ball_dof:a._ball_dof+3]]
                    np.testing.assert_allclose(pos,trial['state'],atol=1.e-9,rtol=0.)
                track.append(None if x is None else x.tolist())
                u = np.r_[tape[i],0.] if i<entry['lead']+32 else np.zeros(6)
                actions.append(u.tolist())
            _,_,done,caplimit,_ = a.exchange(np.asarray(u),live.S.MP.FAR_COMMAND)
            assert not caplimit
            if i>=0:
                ev = a.events[begin:]
                won = any(e['side']==1 for e in ev if e['kind']=='legal_return')
                if won or done:
                    break
            assert not done
        else:
            raise RuntimeError('unresolved award')
    finally:
        table.solref[1] = -LEVELS['regular']
    contact = next((e for e in ev if e['kind']=='contact' and e['side']==1),None)
    departure = next((e for e in ev if e.get('collider')=='learner_racket' and e['kind']=='separation'),None)
    assert contact is None or 60*contact['time']>cue+frame
    assert len(track)>frame
    ref = [r['x'] for r in w['pre'][-entry['lead']:]+w['ticks']]
    before,after = [motor.cam.measurement(s) for s in (ref,track)]
    assert before is not None
    if after is not None and contact:
        assert 60*contact['time']>cue+after[0]
    return dict(launch=entry['launch'],hit=contact is not None,won=won,reason=ev[-1].get('reason'),
                matched=[trial['hit'][1]==(contact is not None),trial['award'][1][0]==won],
                speed=departure['velocity'] if departure else None,track=track,frame=frame,state=pos.tolist(),
                prior=before[1].tolist(),measured=after[1].tolist() if after else None,
                actions=live.digest_json(actions),events=ev)


def run(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt29_rally_physics as physics
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.ROOT/'results.json',motor.BANK,live.S.C.NEAR.source.PLAN}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,far,live,roi,roi.ROI,live.S.C,live.S.V,physics,
                 cap,capture,job,rebound,motor,motor.cam,motor.path))
    ref = _read(job.ROOT/'results.json')
    assert all(digest(k)==v for k,v in ref['pins'].items())
    cal = ref['calibration']
    delta = cal['muted']-cal['regular']
    examples = {}
    for i in range(2):
        f = job.ROOT/f'panel-{i}.json'
        files.add(f)
        examples.update((v['launch'],v) for v in [r for r in _read(f)['rows'] if r['leg']==1][:4])
    assert len(examples)==8
    rows = []
    player = motor.Motor(False)
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            probe = phase(a,physics)
            for panel,_,g in capture.games(files):
                for p in g['points']:
                    launch = p['card']['id']
                    if launch in list(examples)[slot::4]:
                        record = collect(a,res,live,roi,p,player,examples[launch],delta)
                        record['panel'] = panel
                        rows.append(record)
                        print(slot,panel,launch,record['matched'],record['reason'],flush=True)
    assert len(rows)==2
    _write(ROOT/f'live-{slot}.json',dict(rows=rows,probe=probe,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'live')

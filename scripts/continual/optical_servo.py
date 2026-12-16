"""CL311. Public camera and rate feedback continuing across different shots."""
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import os
import sys
import numpy as np
from . import surface_session as session, continual_arrival as policy
from .surface_session import cap,capture,motor,LEVELS,digest,_read,_write

ROOT = Path('artifacts/cl311_optical_servo')
LEVEL = (65.,53.)


class Player:
    def __init__(self,arm):
        self.arm = arm
        self.bank = motor.Motor(False)
        self.memory = policy.Stream('empirical')

    def cue(self,h,sign):
        self.f,self.d = policy.table.forecast(self.bank,h)
        adjusted,self.theta = self.memory.read(self.f,self.d)
        self.aim,self.rate,self.clock = policy.request(self.bank,self.arm,h,self.f,adjusted,
                                                      self.theta,'empirical',sign)
        self.servo = policy.servo.Servo('fixed',self.bank.limits)
        self.track = []
        self.observed = False

    def command(self,x,q,reference):
        tick = len(self.track)
        self.track.append(x)
        if not self.observed:
            sample = motor.cam.measurement(self.track)
            if sample is not None:
                assert tick==sample[0]
                self.memory.write(self.f,self.d,sample[1],None)
                self.observed = True
        if tick>=min(46,int(np.ceil(self.clock+2))):
            return np.zeros(5)
        return self.servo.step(q[:5],reference[:5],self.aim,self.rate,self.clock-tick)[0]


def play(a,res,live,roi,point,player,level,ready,sign):
    camera,rig,stride,lo,hi = res
    a.launch(point['shot'],card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    table = a.model.geom('table')
    assert table.solref[1]==-LEVELS['regular']
    hist_tick,stored = cap.index(point,1)
    ref = np.array(ready)
    cue = None
    reads,commands,timings = [],[],[]
    prior = player.memory.memory.n
    try:
        for t in range(hist_tick+150):
            start = perf_counter_ns()
            q = a.joints.copy()
            _,x,*_ = sensor.step(t,camera,q)
            if cue is None and t>point['credit'][0]['t'] and x is not None and x[4]<-.85 and x[1]<=.15:
                cue = t
                assert cue==hist_tick and point['credit'][0]['legal']
                np.testing.assert_array_equal(x,stored['x'])
                np.testing.assert_allclose(np.r_[q,ref],np.r_[stored['q'],stored['ref']],atol=1.e-10,rtol=0.)
                h = dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
                table.solref[1] = -level
                index = len(a.events)
                start_cue = perf_counter_ns()
                player.cue(h,sign)
                cue_ns = perf_counter_ns()-start_cue
            if cue is None:
                assert t<hist_tick
                u = np.array(point['actions'][t])
            else:
                start_call = perf_counter_ns()
                cmd = player.command(None if x is None else x.tolist(),q,ref)
                u = np.r_[cmd,0.]
                stop = perf_counter_ns()
                timings.append([stop-start,stop-start_call])
                assert abs(u).max()<=.8
                reads.append([q.tolist(),ref.tolist()])
                commands.append(cmd.tolist())
            ref = np.clip(ref+stride*u,lo,hi)
            _,_,done,limit,_ = a.exchange(u,live.S.MP.FAR_COMMAND)
            assert not limit
            if cue is not None:
                events = a.events[index:]
                won = any(e['kind']=='legal_return' and e['side']==1 for e in events)
                if won or done:
                    break
            assert not done
        else:
            raise RuntimeError('unresolved award')
    finally:
        table.solref[1] = -LEVELS['regular']
    contact = next((e for e in events if e['kind']=='contact' and e['side']==1),None)
    label = motor.cam.measurement(player.track)
    assert player.observed==(label is not None)
    if label is not None and contact:
        assert cue+label[0]<60*contact['time']
    return dict(launch=point['card']['id'],cue=cue,h=h,prior=prior,theta=player.theta.tolist(),
                sign=sign,u=commands,reads=reads,hit=contact is not None,won=won,events=events,
                track=player.track,ns=timings,cue_ns=cue_ns)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    panel,level = slot%2,LEVEL[slot//2]
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,body.MODEL,live.S.C.NEAR.source.PLAN}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,far,live,roi,roi.ROI,live.S.C,live.S.V,body,cap,capture,
        session,policy,policy.servo,policy.flight,policy.table,policy.control,policy.table.prior,
        motor,motor.prior,motor.cam,motor.path))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    rows = []
    player = Player(body.Arm())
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
                    sign = (-1,1)[(len(rows)+panel)%2]
                    rows.append(play(a,res,live,roi,p,player,level,ready,sign))
                    print(slot,len(rows),flush=True)
    assert len(rows)==[15,13][panel]
    _write(ROOT/f'live-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,level=level,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

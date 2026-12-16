"""CL312. One public policy from the first incoming camera cue to the arm's failure."""
from pathlib import Path
import os
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch
import numpy as np
from . import optical_servo as live,credit_cue
from .optical_servo import cap,capture,policy,motor,digest,_read,_write

ROOT = Path('artifacts/cl312_unassisted')


class Rally:
    def __init__(self,arm,online):
        self.player = live.Player(arm)
        if not online:
            self.player.memory = policy.Stream('reset')

    def begin(self,sign):
        self.sign = sign
        self.active = False
        self.waiting = False
        self.phase = 0
        self.requests = []

    def point(self):
        self.active = False
        self.waiting = False

    def step(self,receipt,x,q,ref):
        p = self.player
        if receipt:
            self.waiting = True
            self.active = False
        if self.waiting and credit_cue.eligible('credit',x,True) and x[1]>motor.cam.PLANE:
            p.cue(dict(x=x,q=q,ref=ref),self.sign)
            self.requests.append(dict(tick=self.phase,sign=self.sign,clock=p.clock,
                                history=p.memory.memory.n,estimate=p.theta.tolist()))
            self.sign *= -1
            self.waiting = False
            self.active = True
        self.phase += 1
        if not self.active:
            return np.zeros(5)
        return p.command(x,q,ref)


def point(a,res,env,roi,agent,shot,card,ready,opening,k,judge):
    camera,rig,stride,lo,hi = res
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    ref = np.array(ready)
    agent.point()
    receipt = False
    actions,obs,times = [],[],[]
    t = 0
    while True:
        start = perf_counter_ns()
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        x = None if x is None else x.tolist()
        begin = perf_counter_ns()
        cmd = agent.step(receipt,x,q,ref)
        stop = perf_counter_ns()
        obs.append([receipt,x,q[:5].tolist(),ref[:5].tolist()])
        times.append([stop-start,stop-begin])
        u = np.r_[cmd,0.]
        assert np.max(abs(u))<=.8
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u,lo,hi)
        before = len(a.events)
        _,_,done,limit,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[before:])
        if done:
            break
        t += 1
    stats = judge.native_stats(a.events)
    count = judge.update_count(opening,stats)
    return dict(point_index=k,shot=shot,card=card,actions=actions,obs=obs,times=times,
                events=list(a.events),placements=a.point_placements(),terminal=stats['official_terminal'],
                opening_count=opening,closing_count=count['closing'],reason=count['reason'],
                counted_times=stats['near_score_times'],offers=stats['far'])


def source(panel):
    return capture.live.ROOT/f'panel-{panel}/case-0/frozen/direct/protocol.json'


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    panel,online = slot%2,slot<2
    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,body.MODEL,plan,source(panel)}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,cap,capture,
          credit_cue,live,policy,policy.servo,policy.flight,policy.table,policy.control,policy.table.prior,
          motor,motor.prior,motor.cam,motor.path))
    ready = _read(plan)['ready']
    deck = _read(source(panel))['deck']
    reserve = iter(deck['continuation_ids'])
    games = []
    agent = Rally(body.Arm(),online)
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i,card in enumerate(deck['assessment']):
                points = []
                count = 0
                agent.begin((-1,1)[i%2])
                while True:
                    p = point(a,res,env,roi,agent,deck['shots'][str(card['id'])],card,ready,count,len(points),w.W)
                    points.append(p)
                    count = p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                    extra = next(reserve,None)
                    if extra is None:
                        break
                    card = dict(card,id=extra)
                games.append(dict(points=points,returns=count,complete=p['reason']=='arm_fault',
                             requests=agent.requests,history=agent.player.memory.memory.n))
                print(slot,i,count,p['reason'],len(agent.requests),flush=True)
    _write(ROOT/f'live-{slot}.json.gz',dict(games=games,cpu=process_time()-start,online=online,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

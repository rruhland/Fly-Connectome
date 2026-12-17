"""CL426. Native games with unannounced latency in the public image stream."""
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from . import visual_sync as skill,live_velocity as previous,image_delay_trials as prior
from .live_velocity import game,replay,allocation,fit,digest,_read,_write
from .visual_sync import ROLES

ROOT = Path('artifacts/cl426_visual_sync')
SCHEDULE = (6,3,0,6)


class Player:
    def __init__(self,arm,role,train,mats):
        self.bank = game.game.motor.Motor(False)
        self.tracker = skill.Tracker(arm,mats,role)
        self.delay = self.tracker.delay
        self.memory = SimpleNamespace(memory=self.delay)
        self.train = train

    def cue(self,h,sign):
        q,u = prior.prior.read(self.bank.observer,self.train,h,sign)
        self.theta = np.array([float(self.delay.age),0.])
        self.clock = 60*q[2]
        self.move = skill.Movement(u,self.clock,self.bank.limits)

    def command(self,x,q,ref):
        return self.move.step(ref,self.delay.age)


class Rally(game.source.Rally):
    def __init__(self,arm,role,train,mats):
        self.player = Player(arm,role,train,mats)

    def begin(self,sign):
        super().begin(sign)
        if self.player.delay.role=='reset':
            self.player.delay.reset()

    def point(self):
        super().point()
        self.player.tracker.point()

    def control(self,receipt,x,q,ref,rays):
        self.player.tracker.step(q,rays)
        return super().step(receipt,x,q,ref)


def point(a,res,env,roi,agent,shot,card,ready,opening,k,judge,delay,optics):
    camera,rig,stride,lo,hi = res
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    ref = np.array(ready)
    agent.point()
    receipt = False
    actions,obs,times,frames,est = [],[],[],[],[]
    t = 0
    while True:
        start = perf_counter_ns()
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        x = None if x is None else x.tolist()
        frames.append(skill.observe(camera.capture(),optics) if t%4==0 else None)
        obs.append([receipt,x,q[:5].tolist(),ref[:5].tolist()])
        packet,rays = (obs[t-delay][1],frames[t-delay]) if t>=delay else (None,None)
        begin = perf_counter_ns()
        cmd = agent.control(receipt,packet,q,ref,rays)
        stop = perf_counter_ns()
        est.append(agent.player.delay.age)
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
    return dict(point_index=k,shot=shot,card=card,actions=actions,obs=obs,times=times,rays=frames,ages=est,
                events=list(a.events),placements=a.point_placements(),terminal=stats['official_terminal'],
                opening_count=opening,closing_count=count['closing'],reason=count['reason'],
                counted_times=stats['near_score_times'],offers=stats['far'])


def parameters(arm,files):
    mats,optics = skill.cameras(arm,files)
    ids,keys,values = fit.load(files)
    return (keys[::16],values[::16]),mats,optics


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    train,mats,_ = parameters(arm,set())
    agent = Rally(arm,data['role'],train,mats)
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==len(deck['assessment'])==16
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        d = SCHEDULE[i//4]
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for t,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(t in paid)
                np.testing.assert_array_equal(ref,r)
                pkt,rays = (p['obs'][t-d][1],p['rays'][t-d]) if t>=d else (None,None)
                cmd = agent.control(receipt,pkt,np.array(q),ref,rays)
                assert agent.player.delay.age==p['ages'][t]
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.delay.n


@contextmanager
def context():
    from scripts.experimental import tt54_packed_stereo as render
    files = {Path(__file__),Path(render.__file__).with_suffix('.cpp')}
    files.update(Path(v.__file__) for v in (render,allocation,previous,skill,skill.timing,skill.interface,
                 skill.interface.sensor,skill.stereo,skill.stereo.cam,prior,prior.prior,prior.prior.motor,
                 fit,game,game.source,replay))
    def build(arm,role):
        nonlocal optics
        train,mats,optics = parameters(arm,files)
        return Rally(arm,role,train,mats)
    index,optics = -1,None
    def play(*args):
        nonlocal index
        if args[9]==0:
            index += 1
        return point(*args,delay=SCHEDULE[index//4],optics=optics)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save,check=check),
          patch.object(game.game,'point',play),patch.object(game.allocation,'ALLOCATION',allocation.ALLOCATION)):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)

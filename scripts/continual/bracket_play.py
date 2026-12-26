"""CL1304. Measure the clock during the existing unloaded return to Ready."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import sliding_switch as prior,bracket_clock as sensor
from .sliding_switch import play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights

ROOT = Path('artifacts/cl1304_bracket_play')
ROLES = ('online',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def observe(world,angle,design,device,seed):
    assert world.times[0]<=-2.5 and world.times[-1]==-.5
    stream = sensor.view.camera.Stream(world.rig,device,False,seed+33000)
    rng = np.random.default_rng(seed+51000)
    def empty(t):
        return replace(world.sample(t),ball=None,fingers=None)
    with sensor.view.mount(angle,design):
        now = .096
        while now<1.97:
            stamp = now-2.5
            assert world.times[0]<min(device.exposure(stamp))<stamp<world.times[-1]
            image = stream.image(stamp,empty)
            stream.index += 1
            yield [now,*sensor.read(image)]
            now += .048 if rng.random()<.088 else .032


def calibrate(encoders,frames,prior_ms):
    if len(encoders)!=60:
        raise ValueError('Expected both seconds of return motion')
    estimates = []
    for i in (0,1):
        q = encoders[i*30:(i+1)*30]
        block = [f for f in frames if i<=f[0]<i+1]
        data = dict(active=i,exchanges=[dict(sampled=i+k/30,q=np.radians(v).tolist()) for k,v in enumerate(q)],
                    samples=[dict(stamp=t,sampled=t) for t,_,_ in block])
        result = sensor.measure(data,block)
        estimates.append(result.get('short'))
    best = max(filter(None,estimates),key=lambda r:r['correlation'],default=None)
    use = bool(best and best['correlation']>.985)
    return dict(ms=best['ms'] if use else prior_ms,used=use,estimates=estimates)


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            (key,_,angle,j),_,_,_ = item
            frames = []
            advance = prior.prior.Ball.advance
            def capture(w,i,steps):
                advance(w,i,steps)
                if w.kind=='empty' and i==-16:
                    assert not frames
                    age = sensor.audit.drop_start.SIDE[g][int(1<=j<5)]
                    device = sensor.previous.Sensor(age=age*.001)
                    frames.extend(observe(w,angle,sensor.DESIGN[g],device,key['seed']))
            def send(header,sample):
                if sample is not None and 'delay' in sample:
                    assert sample['delay']==initial['startup_ms']*.001
                    sample = dict(sample,delay=initial['delay_ms']*.001)
                return engine(header,sample)
            with (patch.object(prior.prior.Ball,'advance',capture),
                  inner(send,g,item,last,learner) as (initial,act,worlds)):
                assert frames
                initial['startup_ms'] = initial['delay_ms']
                choice = calibrate([t['encoder'] for t in initial['prefix']['prep']],frames,initial['startup_ms'])
                initial.update(delay_ms=choice['ms'],bracket=choice,prep_frames=frames)
                yield initial,act,worlds
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)

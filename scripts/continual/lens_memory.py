"""CL1305. A timing memory from side images seen during ordinary play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from .bracket_play import prior,play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,FIRST,INITIAL,weights,sensor,ROLES

ROOT = Path('artifacts/cl1305_lens_memory')
SIDE = ((36,72),(70,39),(42,74),(67,32))
DESIGN = ((-183,46,14,205),(-178,37,11,233),(-194,42,13,227),(-169,51,15,211))
METHODS = ('online','startup')


def path(g):
    return ROOT/METHODS[g//4]/f'part-{g%4}.json.gz'


def estimate(ticks,frames):
    data = dict(active=next((float(t) for t,q,s in ticks if s),None),
                exchanges=[dict(sampled=float(t),q=np.radians([0,*q,0]).tolist()) for t,q,s in ticks],
                samples=[dict(stamp=float(t),sampled=float(now)) for t,now,b,u in frames])
    return sensor.measure(data,[(t,b,u) for t,now,b,u in frames]).get('short')


def update(age,fit):
    return fit['ms'] if fit and fit['correlation']>.985 else age


@contextmanager
def setup(g,method):
    with patch.object(sensor.audit.drop_start,'SIDE',SIDE),prior.setup(g):
        inner = play.episode
        previous = None
        @contextmanager
        def episode(engine,g,item,last,learner):
            nonlocal previous
            (_,_,angle,j),_,_,_ = item
            frames,ticks = [],[]
            @contextmanager
            def collect():
                stream = sensor.view.camera.Stream
                image = stream.image
                offer = play.sim.motor.offer
                seen = {}
                def look(self,t,sample):
                    im = image(self,t,sample)
                    if not self.wrist:
                        seen[t] = sensor.read(im)
                    return im
                def record(*args,**kwargs):
                    r = offer(*args,**kwargs)
                    ticks.extend([t['obs']['now'],t['encoder'],t['started']] for t in r['trace'])
                    for d in r['detections']:
                        gate = d['gate']
                        frames.append([gate['stamp'],gate['read'],*seen[gate['stamp']]])
                    return r
                with patch.object(stream,'image',look),patch.object(play.sim.motor,'offer',record):
                    yield
            def send(header,sample):
                if sample is None or 'delay' not in sample:
                    return engine(header,sample)
                assert sample['delay']==initial['startup_ms']*.001
                out = engine(header,dict(sample,delay=initial['delay_ms']*.001))
                return out
            with (sensor.view.mount(angle,DESIGN[g]),
                  inner(send,g,item,last,learner) as (initial,act,worlds)):
                initial['startup_ms'] = initial['delay_ms']
                if previous is None:
                    assert j==0
                    previous = initial['startup_ms']
                if method=='online':
                    initial['delay_ms'] = previous
                with collect():
                    yield initial,act,worlds
                assert len(ticks)==75 and frames
                fit = estimate(ticks,frames)
                initial.update(lens_frames=frames,lens_fit=fit,clock_method=method)
                previous = update(previous,fit)
        with patch.multiple(play,ROOT=ROOT/method,ROLES=ROLES,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    for method in METHODS:
        with setup(g,method):
            play.generate(g)

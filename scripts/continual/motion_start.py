"""CL1005. Retain the observed alignment and physical state for a first drop."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_axes as fit, session_play as play
from .session_play import job,sim,trial

ROOT = Path('artifacts/cl1005_motion_start')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('learn','level','static','opposite')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    for j in range(4):
        seed = 100501+4*g+j
        rng = np.random.default_rng(seed+1005000)
        key = dict(seed=seed,sign=(-1,0,1)[(g+j)%3],flex=bool((j+g//2)%2),
                   mode='roll' if g in (1,2) else 'slow',swap=False)
        level = None if j==3 else (.74,.83)[(j+g)%2]
        angle = (-1)**(g+j)*rng.uniform(.6,2.75)
        offset = rng.uniform(-2.3,2.3)
        y,z = play.pivot.fit.displacement(angle-offset,rng.uniform(.085,.11))
        wrist = ((2*g+j)%4,y+rng.uniform(-.011,.011),z+rng.uniform(-.008,.008),rng.uniform(-2.,2.))
        yield (key,level,angle,0),((g+3*j)%4,6100+4*g+j),wrist,offset


def images(w,sensor,seed,stops):
    from .desk_marks import black_face
    stream = sim.play.desk.optics.Stream(w.rig,sensor,False,seed+100000)
    views = []
    for end in stops:
        frames = []
        for j in range(5):
            stamp = (end-stops[-1]-55-5+j)/30.
            assert w.times[0]<=min(sensor.exposure(stamp))<=max(sensor.exposure(stamp))<=stamp<=w.times[-1]
            image = stream.image(stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
            stream.index += 1
            center,shape = black_face(image)
            if shape is not None:
                a = fit.earlier.scene.visual_level.ellipse(shape)
                if a is not None:
                    frames.append([*center,a,*np.sqrt(np.linalg.eigvalsh(shape))])
        views.append(frames)
    return views


def infer(views,q,k):
    poses = json.loads(subprocess.check_output(['node',str(SCRIPT)],input=json.dumps(q).encode()))
    guesses = fit.earlier.predict(views,poses)
    value = 0. if k=='level' else guesses['static' if k=='static' else 'both']
    return dict(estimate=value,predictions=guesses)


@contextmanager
def episode(engine,g,item,k,model):
    commands,stops = fit.commands(model['axes'],'opposite' if k=='opposite' else 'learned')
    q = []
    def observe(header,sample):
        response = engine(header,sample)
        if header and header.get('pause'):
            q.extend(response['warm'][i-1]['encoder'] for i in stops)
        return response
    class Initial:
        @staticmethod
        def read(x):
            return infer(x,q,k)
    def side(w,sensor,seed):
        return images(w,sensor,seed,stops)
    with patch.multiple(play,warmup=lambda _:commands.tolist(),empty_observation=side):
        with play.episode(observe,g,item,None,Initial()) as run:
            yield run


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = json.loads((fit.ROOT/'results.json').read_text())['model']
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (play.previous.source.parent.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(play.SCRIPT) as engine):
        for item in offers(g):
            key,level,angle,j = item[0]
            for k in ROLES:
                with episode(engine,g,item,k,model) as (initial,policy,worlds),job.pair.stream(policy) as act:
                    out = sim.motor.offer(key,k,body,lambda header,obs:act(None,obs))
                    assert len(worlds)==1
                rows.append(dict(out,**initial,level=level,angle=angle,offer=j,estimate=initial['cue']['estimate']))
                print(g,key['seed'],k,len(out['contacts']),out['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    generate(int(sys.argv[1]))

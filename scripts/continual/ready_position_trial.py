"""CL1705. Condition actuator estimates on the initial ordinary preparation."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import response_trial as prev, ready_from_table as train, local_pitch
from .response_trial import active,src,gap,actor,carrier,run,roster

ROOT = Path('artifacts/cl1705_ready_position_trial')
JS = Path(__file__).with_suffix('.cjs')
FIRST = 170501
HEIGHTS = np.random.default_rng(170500).integers(210,261,(4,9)).tolist()
ANGLES = tuple((x,x) for x in (2.75,-3.45,3.25,-2.95))
AGE = (.015,-.005,.020,.005)
MODES = ('prior','ready','reverse','reset')
TRAIN = train.ROOT/'results.json.gz'


def level(g,j):
    band = (.62,.78) if g<2 else (.60,.80)
    return None if j==8 else band[(g in (1,2))^(j in (2,3))]


def placement(g):
    rng = np.random.default_rng(1705100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def launch(seed):
    rng = np.random.default_rng(1705000+seed)
    v,w = (.055,8.) if (seed-FIRST)//9<2 else (.070,18.)
    return rng.uniform(-v,v),np.r_[rng.uniform(-w,w),rng.uniform(-3.,3.,2)]


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


def estimate(initial,mode,constants):
    prep = initial['prefix']['prep']
    u = np.array([r['issued'][1:4] for r in [initial['idle'][-1],*prep[:-1]]])/run.STEP
    q = np.array([r['encoder'][1:4] for r in prep])/run.STEP
    assert len(u)==len(q)==60
    if mode=='prior':
        return run.start(1)[0,:24]
    # Only the covariance traces from simulated table practice are used.
    w = train.initial(u,q,constants)[4,:24].copy()
    return w.reshape(3,8)[[1,0,2]].ravel() if mode=='reverse' else w


def learned():
    d = json.loads(gzip.decompress(TRAIN.read_bytes()))
    return np.array(d['mean']),np.array(d['covariance'])


@contextmanager
def config():
    with patch.multiple(active,JS=JS,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,
                        AGE=AGE,placement=placement,level=level,launch=launch):
        yield


@contextmanager
def condition(g,mode,receipts,log=None):
    assert mode in MODES
    role = 'reset' if mode=='reset' else 'tree'
    constants = learned()
    with config(),active.condition(g,role,receipts,log) as sim:
        offers = [(key,(side,170500+g),hand,offset)
                  for key,(side,_),hand,offset in sim.play.offers(g)]
        episode = sim.play.episode
        original = local_pitch.state
        current = seed = None
        def remember(profile):
            nonlocal current
            current = profile
            return original(profile)

        @contextmanager
        def wrap(engine,*args):
            nonlocal seed
            pending = None
            def send(header,sample):
                nonlocal pending
                if pending is not None and sample is not None:
                    sample = dict(sample,readyEstimate=pending.tolist())
                    pending = None
                return engine(header,sample)
            with episode(send,*args) as data:
                initial = data[0]
                if seed is None or mode=='reset':
                    if seed is None:
                        seed = estimate(initial,mode,constants)
                    current.model.w[:] = seed
                    initial['local_body'][:] = original(current)
                    pending = seed
                yield data
                assert pending is None
        with patch.object(local_pitch,'state',remember),patch.multiple(sim.play,
                         offers=lambda _:offers,path=lambda k:path(k,mode),episode=wrap):
            yield sim


def generate(g,mode):
    assert mode in MODES and not path(g,mode).exists()
    files = [Path(__file__),ROOT/'PROTOCOL.md',JS,TRAIN,prev.actor.JS,actor.JS,carrier.JS,
             gap.job.JS,gap.cap.JS,run.BASE,actor.ROOT/'fit.json.gz',train.fit.FIT,
             gap.job.law.response.PRIOR,*(Path(m.__file__) for m in
             (prev,train,local_pitch,active,gap,gap.job,gap.sim,gap.gap,carrier,actor,roster,
              gap.job.base,gap.job.host,gap.job.camera))]
    receipts,log = [],[]
    with condition(g,mode,receipts,log) as sim:
        files.extend(Path(m.__file__) for m in (sim.play,sim.play.job.run))
        sim.play.generate(g)
        assert len(receipts)==len(log)==len(gap.OFFERS)
    with (ROOT/f'cost-{mode}-{g}.json').open('x') as f:
        json.dump(dict(cpu=gap.job.base.cpu(),pins=src.pins(files+[path(g,mode)]),
                  receipts=receipts,log=log),f,allow_nan=False)
        f.write('\n')
    print(g,mode,gap.job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(int(sys.argv[1]),sys.argv[2])

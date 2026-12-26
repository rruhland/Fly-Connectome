"""CL1377. Closed-loop release histories. All mechanics stay outside the learner."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import rebound_context as fit, rebound_lesson as memory, short_follow as previous
from .short_follow import play,player,desk,camera_carry,changing_clock,INITIAL,weights,ROLES

ROOT = Path('artifacts/cl1377_rebound_play')
MODEL = ROOT/'policy.json'
MODES = ('carry','neutral','flipped','shared')
MODE = MODES[0]
FIRST = 137701
LEVEL = (.605,.625)
HEIGHTS = ((230,254,218,242,269,227,246,258,241),(253,231,238,218,260,246,220,264,237),
           (214,243,264,224,243,252,231,204,245),(245,222,251,235,216,270,248,226,239))
ANGLES = ((-3.3,3.4),(3.5,-3.1),(-3.5,3.2),(3.4,-3.7))
base = previous.prior.prior.prior


def level(g,j):
    return None if j==8 else LEVEL[g//2]


def adjustment(g,j):
    return .14 if (g in (0,3))^bool(2<=j<=4) else -.08


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1377100+seed)
    sign = 1 if g in (0,2) and 3<=j<=5 else -1
    return np.r_[sign*rng.uniform(13.,25.),rng.uniform(-4.,4.,2)]


def offers(g):
    rng = np.random.default_rng(1377000+g)
    offset = rng.uniform(-1.15,1.15)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.6,1.6)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((5-g)%4,23770+g),wrist,offset


class Material(base.Ball):
    def __init__(self,rig,seed,kind):
        super().__init__(rig,seed,kind)
        self.slow = adjustment(*divmod(seed-FIRST,9))

    def move(self,dt,gravity,previous,current,t):
        # At an impact the incoming speed is relative to the moving contact point.
        nominal = self.elasticity
        if nominal is None:
            return super().move(dt,gravity,previous,current,t)
        v = self.velocity.copy()
        if gravity:
            v[2] -= 9.81*base.physics.INTERVAL/20
        before,face = self.rig.face(previous),self.rig.face(current)
        n,n0 = current.rotation[:,2],previous.rotation[:,2]
        delta = self.ball+v*dt-face
        lift = ((face-before)@n-delta@(n-n0))/dt
        self.elasticity = nominal+fit.study.response(lift-v@n,self.slow)
        try:
            return super().move(dt,gravity,previous,current,t)
        finally:
            self.elasticity = nominal


def policy():
    d = json.loads(fit.MODEL.read_text())
    models = {k:d['models'][k]['w'] for k in fit.MODES}
    motor = {k:models['context'][:44] for k in ('one','pair')}
    return dict(models=models,motor=motor,best=motor,w=[0.]*6,training=d['training'])


def readout(info,mode,prior):
    v = dict(neutral=fit.DEFAULT,shared=fit.DEFAULT,carry=prior,flipped=2*fit.DEFAULT-prior)[mode]
    return fit.readout(np.array(info['models']['shared' if mode=='shared' else 'context']),v).tolist()


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    info = json.loads(MODEL.read_text())
    assert info==policy()
    with (patch.multiple(previous,ROOT=ROOT,MODE=MODE,FIRST=FIRST,HEIGHTS=HEIGHTS,
                         ANGLES=ANGLES,spin=spin,offers=offers,LEVEL=LEVEL),
          patch.object(previous.prior,'MODEL',MODEL),patch.object(base,'Ball',Material),previous.setup(g)):
        episode = play.episode
        offer = play.sim.motor.offer
        prior = fit.DEFAULT

        @contextmanager
        def wrap(engine,*args):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,pitch=readout(info,MODE,prior))
                if header and header.get('commands'):
                    header = dict(header,association='online')
                return engine(header,sample)
            with episode(send,*args) as data:
                yield data

        def feedback(*args,**kwargs):
            nonlocal prior
            out = offer(*args,**kwargs)
            lesson = memory.observe(out['detections'],[(s['obs']['now'],s['encoder']) for s in out['trace']])
            out.update(material_prior=prior,material_lesson=lesson)
            prior = memory.update(prior,lesson)
            return out
        with (patch.multiple(play,episode=wrap,SCRIPT='rebound_play'),
              patch.object(play.sim.motor,'offer',feedback)):
            yield


if __name__=='__main__':
    if sys.argv[1]=='policy':
        MODEL.write_text(json.dumps(policy(),allow_nan=False)+'\n')
    else:
        slot = int(sys.argv[1])
        MODE = MODES[slot//4]
        path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with setup(slot%4):
            play.generate(slot%4)

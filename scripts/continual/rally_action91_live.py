"""CL2091. Optional acquired readout restricted to supported wide movements."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import rally_action91 as motor

ROOT = Path('artifacts/cl2091_rally_action')
CALIBRATION = ROOT/'calibration.npz'
BANK = ROOT/'skills.npz'


def fence(cost):
    first,third = np.quantile(np.log1p(cost),[.25,.75])
    return float(np.expm1(third+1.5*(third-first)))


def estimate(bank,address):
    distance = np.linalg.norm((bank.keys-address)/motor.WIDTH,axis=1)
    nearest = np.argpartition(distance,20)[:20]
    return float(np.median(bank.cost[nearest]))


@dataclass(frozen=True)
class Skill:
    banks: list
    limits: list
    eye: object
    lag: object
    body: tuple


def load(files):
    from scripts.experimental import tt1065_rotary_transfer as optical
    support = motor.support.support
    files.update([BANK,CALIBRATION,optical.MODEL,Path(__file__),
                  *(Path(m.__file__) for m in (motor,optical,motor.vision,motor.vision.transit,
                     motor.vision.transit.cam,motor.response,motor.support,support,support.stock,
                     support.stock.first))])
    with np.load(BANK) as bank:
        banks = [motor.Map(*(bank[k+i] for k in 'kzc')) for i in ('0','1')]
    with np.load(CALIBRATION) as data:
        eye = motor.vision.transit.Readout()
        eye.w,eye.cov,eye.n = data['w'],data['cov'],int(data['observations'])
        lag = motor.response.Inverse(data['gram'],data['rhs'],int(data['n']))
        body = optical.Arm(),data['shift']
    return Skill(banks,[fence(m.cost) for m in banks],eye,lag,body)


class Wide:
    """The caller must continue its prior drive until this module takes over."""
    def __init__(self,skill,limits,f,previous,last):
        self.skill = skill
        self.stroke = motor.Stroke(skill.banks,skill.eye,skill.lag,skill.body,limits,f,previous,last,late=True)
        self.use = self.cost = None

    def step(self,x,q,ref,original):
        if self.use is False:
            return original
        actor = self.stroke
        k = len(actor.frames)
        u = actor.step(x,q,ref,original)
        if k==motor.K:
            i = int(actor.front)
            self.cost = estimate(self.skill.banks[i],actor.reads[0][1])
            self.use = self.cost <= self.skill.limits[i]
        return u if self.use else original


def extend(base):
    """Keep the ordinary optical learners, movement preparation and recovery."""
    class Controller(base):
        def __init__(self, *args, wide_skill, **kwargs):
            super().__init__(*args,**kwargs)
            self.wide_skill = wide_skill

        def point(self):
            super().point()
            self.active_wide = None

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            if self.branch=='wide':
                self.active_wide = Wide(self.wide_skill,self.limits,f,self.previous_q,self.previous)

        def step(self,receipt,x,q,ref,view):
            original = super().step(receipt,x,q,ref,view)
            if self.ordinary.recovering:
                self.active_wide = None
            if self.active_wide is None:
                return original
            u = self.active_wide.step(x,q,ref,original)
            self.previous = np.array(u[:5])
            return u
    return Controller

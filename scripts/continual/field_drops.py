"""CL1956. Offline stationary releases and a delayed pinhole training sensor."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import gzip
import json
import numpy as np

from . import field_court as c

OLD = Path("artifacts/cl1938_steady_sessions/results.json.gz")
CURVES = Path("artifacts/cl1939_directional_response/results.json.gz")


@lru_cache(maxsize=1)
def models():
    # Four different tools and four paired arm responses, no recorded tape.
    raw = json.loads(gzip.decompress(OLD.read_bytes()))["rows"]
    cfg = [c.stationary(r["broad"]["params"],(0.,0.,.22)) for r in raw
           if r["i"]%6==0 and r["panel"]=="soft"]
    assert len(cfg)==4
    fits = json.loads(gzip.decompress(CURVES.read_bytes()))["curves"]
    return np.array(cfg),np.array([fits[x] for x in ("pool","signed","delay","lead")])


@dataclass(frozen=True)
class Drops:
    params: np.ndarray
    delay: np.ndarray
    scale: np.ndarray
    errors: np.ndarray

    def repeat(self,reps):
        return Drops(*(np.concatenate([x]*reps,axis=0) for x in
                       (self.params,self.delay,self.scale,self.errors)))


def draw(rng,n,steps,group="broad"):
    p,resp = models()
    if group not in ("quick","soft","broad","desk","lively"):
        raise ValueError(group)
    rand = rng.uniform
    ix = rng.integers(0,4,n)
    x = p[ix].copy()
    # Hold the Ready and change only object and actuator families and tilt.
    speed = .84 if group=="quick" else 1.
    x[:,31:58] = p[ix,31:58]
    gain = x[:,31:58].reshape(n,3,9)
    mix = rng.integers(0,4,n)
    if group=="desk":
        portion = np.ones(n)
    elif group=="broad":
        portion = rand(0.,1.,n)
    else:
        portion = np.zeros(n)
    asym = resp[mix]
    g = gain[:,:,-1].copy()
    asym = asym/asym[:,0,:,8,None][:,None]*g[:,None,:,None]
    original = np.repeat(gain[:,None,:,:],3,axis=1)
    pulses = original+(asym-original)*portion[:,None,None,None]
    if group=="quick":
        pulses[:,:,:,:8] = pulses[:,:,:,1:]*.40+pulses[:,:,:,:8]*.60
    x[:,31:58] = pulses[:,0].reshape(n,-1)
    x[:,144:192] = (pulses[:,1:,:,:8]-pulses[:,:1,:,:8]).reshape(n,-1)
    x[:,106] = rng.choice([-1.,0.,1.],n)
    x[:,108] = np.deg2rad(rand(-1.,1.,n)*(1 if group=="quick" else 2.7))
    x[:,109] = rand(*dict(quick=(.74,.80),lively=(.68,.78),soft=(.51,.59),
                           broad=(.52,.78),desk=(.52,.65))[group],n)
    # Set normal consistently with the new tilt at the stationary start.
    base = c.stationary(p[0],(0,0,.22),tilt=0.)
    n0 = base[121:124]
    np.testing.assert_allclose(p[:,:31],np.broadcast_to(p[0,:31],(4,31)),atol=1.e-10)
    a,b,d = n0
    h = np.hypot(a,d)
    x[:,121:124] = np.cos(x[:,108,None])*n0+np.sin(x[:,108,None])*[-b*a/h,h,-b*d/h]
    x[:,115:117] = rand(-.013,.013,(n,2))*speed
    x[:,117] = rand(.194,.249,n)
    x[:,118:120] = rand(-.058,.058,(n,2))*speed
    x[:,120] = rand(-.06,.03,n)
    x[:,138:141] = rand(-1.,1.,(n,3))*[9.,3.,3.]*np.array([speed])
    x[:,141] = rand(.13,.26,n)
    delay = rng.integers(20,53,n) # substeps at 600 Hz, acquisition through decision
    scale = rand(.96,1.04,n)
    e = rng.normal(0.,1.4,(n,steps))
    e[rng.random(e.shape)<.035] = np.nan
    return Drops(x,delay,scale,e)


class Side:
    """Single side pinhole projected through a delayed sample. No hit oracle."""
    def __init__(self,drops,start):
        n = len(start)
        self.delay = drops.delay
        self.noise = drops.errors
        self.scale = .49/565*drops.scale
        self.lanes = np.arange(n)
        self.frames = np.repeat(self.project(start)[:,None],61,axis=1)
        self.gap = np.round(self.frames[:,0])*self.scale
        self.speed = np.zeros(n)
        self.since = np.zeros(n,dtype=int)
        self.live = np.zeros(n,dtype=bool)
        self.active = np.zeros(n,dtype=bool)

    @staticmethod
    def project(a):
        def up(u):
            along = .49-u[...,0]
            lift = u[...,2]-.152
            far = along-.079*lift
            y = 565.*(lift+.079*along)/np.maximum(.025,far)
            x = 565.*(u[...,1]+.043)/np.maximum(.025,far)
            return np.where((abs(x)<320)&(abs(y)<240)&(far>.05),y,np.nan)
        return up(a[...,c.BALL])-up(a[...,c.FACE])

    def read(self,t):
        self.since += 1
        value = self.frames[self.lanes,60-self.delay]+self.noise[:,t]
        gap = np.round(value)*self.scale
        good = np.isfinite(gap) & (gap>-.005) & (gap<.31)
        rate = (gap-self.gap)*30/self.since
        self.active |= good & ~self.live & (rate<-.45) & (gap<.24) & (self.since<=2)
        self.live |= self.active
        self.speed = np.where(good,rate,self.speed)
        self.gap = np.where(good,gap,self.gap)
        self.since = np.where(good,0,self.since)
        self.active &= self.since<=5
        return self.gap,self.speed,self.active

    def record(self,dense):
        # Retain the 20 uniform physics instants in each 22-sample block.
        self.frames[:,:41] = self.frames[:,20:]
        self.frames[:,41:] = self.project(dense[:,[0,1,2,3,*range(5,20),21]])

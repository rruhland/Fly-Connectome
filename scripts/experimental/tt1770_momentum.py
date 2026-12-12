"""A public, direct signed joint residual learned from paired practice rewards."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/tt1770_momentum')
BANK = ROOT/'policy.npz'


def cue(ticks):
    """Read only the seven initial frames. Mirror lateral coordinates on the left."""
    if len(ticks)<7 or ticks[0]['x'] is None or ticks[6]['x'] is None:
        return None
    x,y,z,vx,vy,vz = ticks[0]['x']
    if vy>=-4.25:
        return None
    eta = (-1.53-y)/vy
    wing = x+vx*eta
    if abs(wing)<=.20:
        return None
    sign = np.sign(wing)
    t = ticks[6]
    x,y,z,vx,vy,vz = t['x']
    if vy>=-.85:
        return None
    dt = (-1.53-y)/vy
    tb = (vz+np.sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    if vz<0 and 0<tb<dt:
        rem = (dt-tb)/.88
        vz = .87*(9.81*tb-vz)
        z,dt = .78,rem
    height = z+vz*dt-4.905*dt*dt
    rise = vz-9.81*dt
    q,ref,prev = (np.asarray(a) for a in (t['q'],t['ref'],ticks[5]['q']))
    # Fast inward pitch and extension of the two loaded joints at the decision.
    key = np.r_[(height-.97)/.07,rise/.85,(abs(wing)-.30)/.09,(eta-.20)/.035,
                sign*vx/.90,(q[2]+1.42)/.10,(ref[2]-q[2])/.07,(q[2]-prev[2])/.03,
                (q[1]+1.7)/.075,(ref[3]-q[3])/.17,sign*(ref[0]-q[0])/.15]
    return key,round(60*eta+1.),sign


def basis(clock,sign):
    """One unit in the first channel reproduces the TT1702 release."""
    d = np.arange(6,38)-clock
    b = np.zeros((6,32,5))
    b[0,(d>=-5)&(d<=-3),2] = .16
    b[0,d==-2,2] = .08
    b[1,(d>=-2)&(d<=-1),2] = -.16
    b[2,(d>=-8)&(d<=-6),2] = -.12
    b[3,(d>=-5)&(d<=-2),1] = .10
    b[4,(d>=-6)&(d<=-3),3] = .10
    b[5,(d>=-6)&(d<=-3),4] = .08*sign
    return b


class Policy:
    """Add edit[k-6] to the five active normalized commands, then apply rate limits."""
    def __init__(self,weights):
        self.weights = np.array(weights,float)
        if self.weights.shape!=(12,6) or not np.isfinite(self.weights).all():
            raise ValueError('Invalid fitted movement weights')

    @classmethod
    def load(cls,path=BANK):
        with np.load(path) as data:
            return cls(data['weights'])

    def edit(self,ticks):
        x = cue(ticks)
        if x is None:
            return np.zeros((32,5))
        key,clock,sign = x
        z = np.r_[1.,np.clip(key,-3.,3.)]@self.weights
        return np.einsum('i,ijk->jk',np.clip(z,-2.,2.),basis(clock,sign))

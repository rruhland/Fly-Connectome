"""CL2052. Earlier optical turns and measured pitch shape public rate feedback."""
import numpy as np

from . import lateral_memory32 as mark, speed_curve_memory as curve
from . import field_rates

PITCH = 2.*np.pi/4096.
CONTEXT = 4
FEATURES = 6
DIM = CONTEXT*FEATURES*3


class Trace(mark.Trace):
    """Earlier side positions and measured pitch only. Timestamp in camera-host units."""
    def evidence(self,reading):
        if reading is None or not self.valid or self.started is None or len(self.q)<5:
            return None
        points = self.horizontal()
        if len(points)<6:
            return None
        closing,ratio,quality,when,_,_ = reading.arcs[0]
        if not (.48<closing<3.2 and .12<ratio<1.5 and .08<quality<=1.):
            return None
        t,x = np.asarray(points).T
        t = t-when
        velocities = []
        for sign in (-1.,1.):
            use = (.012<=sign*t)&(sign*t<=.147)
            v = mark.velocity(t[use],x[use])
            if v is None:
                return None
            velocities.append(v)
        # Assume a 40 ms exposure age in this approximation. Never use the true age.
        j = np.clip((when-.040-self.started)*30.,0.,len(self.q)-1.)
        q = np.asarray(self.q).sum(axis=1)
        pitch = float(PITCH*np.interp(j,np.arange(len(q)),q))
        before,after = velocities
        impulse = closing*(1.+ratio)
        drift = (after[0]-.65*before[0])/impulse-pitch
        lag = 0. if reading.lag is None else curve.lag(reading.lag)
        return dict(drift=drift,ratio=ratio,lag=lag,quality=quality,pitch=pitch,
                    before=before,after=after,when=when,impulse=impulse)


class Memory:
    """Discount noisy past turn measurements without filling missing data."""
    def __init__(self):
        self.mass = 0.
        self.sum = np.zeros(3)
        self.count = 0

    def add(self,record):
        if record is None:
            return
        w = float(record["quality"])
        v = np.array([record["drift"]/.055,(record["ratio"]-.64)/.105,record["lag"]])
        if not np.isfinite(v).all() or not .08<w<=1.:
            raise ValueError("Bad trace")
        self.mass = .74*self.mass+w
        self.sum = .74*self.sum+w*v.clip(-2.,2.)
        self.count += 1

    def state(self):
        if self.mass==0.:
            return np.zeros(CONTEXT)
        return np.r_[.45,self.sum/self.mass]

    def snapshot(self):
        return [self.count,self.mass,self.sum.tolist()]


def gains(parameters,context):
    x = np.asarray(parameters,float).reshape(-1,CONTEXT,FEATURES,3)
    state = np.asarray(context,float).reshape(-1,CONTEXT)
    if not np.isfinite(x).all() or not np.isfinite(state).all() or (abs(state)>2.001).any():
        raise ValueError("Invalid drift adaptation")
    return np.sum(x*state[:,:,None,None],axis=1)


def adapt(gain,weights,q,dq,gap,speed,offset):
    """Modify the existing direct feedback biases before standard braking and limits."""
    inputs = np.column_stack([np.ones_like(gap),speed/1.4,(gap-.065)/.10,
                              q.mean(axis=1)/14.,dq.mean(axis=1)/5.,offset/.045]).clip(-1.6,1.6)
    bias = np.einsum("nfa,nf->na",gain,inputs)
    result = np.asarray(weights,float).copy()
    result[:,::field_rates.WIDTH] += 4.*np.tanh(bias/4.)
    return result

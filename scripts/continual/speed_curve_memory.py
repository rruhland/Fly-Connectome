"""CL1981. Update a continuous apparent response from public arc errors."""
from dataclasses import dataclass
import numpy as np
from . import speed_curve as observation, field_rates

# x = (1.90 m/s - approach) / .60 m/s. Prior ignores speed dependence.
BASE = .65
NOMINAL = np.array([BASE,0.,0.])
RIDGE = np.array([.045,.22])
AGE = .74
MODES = ("carry","flat","wrong","reverse","raw","first","last","reset","constant")


def lag(value):
    a = np.array(value,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError("Bad response estimate")
    scaled = (a[[0,2]]-[.22,.42])/[.40,.27]
    return float(np.clip(scaled,-1.60,1.60)@np.array([.7,.3]))


@dataclass(frozen=True)
class Estimate:
    level: float
    slope: float
    timing: float
    trust: float
    effective: float

    def values(self):
        return np.array([self.level,self.slope,self.timing,self.trust])

    def ratio(self,approach):
        return np.clip(self.level+self.slope*(1.90-approach)/.60,.25,1.)


class Curve:
    """Retain the normal equations, body mean and effective evidence mass."""
    def __init__(self,mode="carry"):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.information = np.zeros((2,2))
        self.rhs = np.zeros(2)
        self.body = np.zeros(2)
        self.count = 0

    def update(self,record):
        if (record is None or self.mode in ("reset","constant") or
                (self.mode=="first" and self.count)):
            return
        if not isinstance(record,observation.Reading):
            raise ValueError("Expected public measurements")
        arcs = np.asarray(record.arcs,dtype=float)
        if arcs.shape!=(3,6) or not np.isfinite(arcs).all():
            raise ValueError("Bad optical data")
        opening = np.zeros((2,2))
        correction = np.zeros(2)
        for i,(approach,relative,precision,*_) in enumerate(arcs[:2]):
            if not 0.<=precision<=1.:
                raise ValueError("Invalid weight")
            if not precision:
                continue
            if not .45<approach<3.25 or not .1<relative<1.55:
                raise ValueError("Invalid visual turn")
            x = np.array([1.,(1.90-approach)/.60])
            y = relative-BASE+(.003 if i==0 else -.009)
            w = precision*(1. if i==0 else .60)
            opening += w*np.outer(x,x)
            correction += w*x*np.clip(y,-.29,.29)
        body = np.zeros(2)
        if record.lag is not None and np.linalg.norm(record.lag)>1.e-6:
            body = np.array([lag(record.lag),1.])
        if not opening[0,0] and not body[1]:
            return
        old = 0. if self.mode=="last" else AGE
        if opening[0,0]:
            self.information = old*self.information+opening
            self.rhs = old*self.rhs+correction
        if body[1]:
            self.body = old*self.body+body
        self.count += 1

    def estimate(self):
        a = self.information
        fit = np.linalg.solve(a+np.diag(RIDGE),self.rhs)
        level,slope = (fit.clip([-.23,-.15],[.23,.15])).tolist()
        if self.mode=="flat":
            level = float(np.clip(self.rhs[0]/(a[0,0]+RIDGE[0]),-.23,.23))
            slope = 0.
        timing = self.body[0]/max(self.body[1],1.e-10)
        if self.mode=="wrong":
            level,slope,timing = -level,-slope,-timing
        if self.mode=="reverse":
            slope = -slope
        amount = a[0,0]+.07*self.body[1]
        trust = 1.-np.exp(-2.2*amount)
        if self.mode=="raw" and self.count:
            trust = 1.
        if self.mode=="constant":
            trust = 1.
        return Estimate(float(BASE+level),float(slope),float(timing),float(trust),float(amount))

    def save(self):
        return dict(mode=self.mode,information=self.information.tolist(),rhs=self.rhs.tolist(),
                    body=self.body.tolist(),count=self.count,version=1)

    def restore(self,data):
        a,b,c = (np.array(data[k],dtype=float) for k in ("information","rhs","body"))
        n = data["count"]
        if (data["mode"]!=self.mode or data["version"]!=1 or type(n) is not int or n<0
                or a.shape!=(2,2) or b.shape!=(2,) or c.shape!=(2,)
                or not all(np.isfinite(x).all() for x in (a,b,c))
                or not np.array_equal(a,a.T) or np.linalg.eigvalsh(a).min() < -1.e-7
                or c[1]<0 or abs(c[0])>1.601*c[1]):
            raise ValueError("Incompatible response memory")
        self.information,self.rhs,self.body,self.count = a,b,c,n


LEVELS = np.array([.55,.63,.71,.79])
SLOPES = np.array([.0,.047])
TIMING = np.array([-1.,.05,1.10])


def sites(kind):
    if kind=="constant":
        return NOMINAL[None]
    if kind not in ("curve","flat"):
        raise ValueError(kind)
    b = SLOPES if kind=="curve" else SLOPES[:1]
    return np.stack(np.meshgrid(LEVELS,b,TIMING,indexing="ij"),axis=-1).reshape(-1,3)


def features(samples,kind="curve"):
    """Continuously interpolate direct rate gains with response uncertainty."""
    x = np.atleast_2d(samples)
    if kind=="constant":
        return np.ones((len(x),1))
    scale = np.array([.032,.022,.52])
    d = (x[:,None,:3]-sites(kind)[None])/scale
    score = -.5*(d*d).sum(axis=2)
    p = np.exp(score-score.max(axis=1,keepdims=True))
    return x[:,3,None]*p/p.sum(axis=1,keepdims=True)


class Memory(Curve):
    def __init__(self,prior,gains,kind="curve",mode="carry"):
        super().__init__(mode)
        self.prior = np.array(prior,dtype=float)
        self.gains = np.array(gains,dtype=float)
        self.kind = kind
        if (self.prior.shape!=(field_rates.DIM,) or self.gains.shape!=(len(sites(kind)),field_rates.DIM)
                or not np.isfinite(self.gains).all() or not np.isfinite(self.prior).all()):
            raise ValueError("Invalid direct rates")

    def weights(self):
        return self.prior+features(self.estimate().values(),self.kind)[0]@self.gains

    def save(self):
        return dict(super().save(),kind=self.kind)

    def restore(self,data):
        if data.get("kind")!=self.kind:
            raise ValueError("Incompatible learned basis")
        super().restore(data)

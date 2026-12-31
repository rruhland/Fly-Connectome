"""CL1963. Past public motion and observations to a prior over direct motors.

Public API only. No environment or success label in the running learner.
"""
from dataclasses import dataclass
import numpy as np

MOTORS = ("quick","desk","broad")
SLOTS = 3
OPTICS = 7
BODY = 15
WIDTH = BODY+OPTICS
TICK = 2*np.pi/4096


@dataclass(frozen=True)
class Evidence:
    body: tuple
    optics: tuple

    def values(self):
        x = np.array(self.body+self.optics,dtype=float)
        if x.shape!=(WIDTH,) or not np.isfinite(x).all():
            raise ValueError("Invalid evidence")
        return x


def response(issued,measured):
    """Local ridge response in early, middle and later bins of the current trial."""
    u,q = np.asarray(issued),np.asarray(measured)
    du = np.diff(u,axis=0)
    dq = np.diff(q,axis=0)
    # Last issued increment has no encoder endpoint here. No imagined endpoint.
    t = np.arange(len(du))
    lag = t[:,None]-t[None,:]
    phi = np.array([((lag>=lo)&(lag<hi)).astype(float)@du for lo,hi in
                    ((0,2),(2,4),(4,6),(6,9))])
    design = phi.transpose(2,1,0)
    r = np.linalg.solve(design.transpose(0,2,1)@design+12.*np.eye(4),
                        design.transpose(0,2,1)@dq.T[:,:,None])[:,:,0]
    amplitude = np.sqrt(np.mean(dq*dq,axis=0))
    return tuple(map(float,np.column_stack((r,amplitude)).ravel()))


def encode(q,reference,height,speed):
    """Exchanges are ordered from first enabled action, positions pre-write."""
    n = min(len(q),15)
    if n<9:
        return None
    h = np.asarray(height[:n])
    v = np.asarray(speed[:n])
    if not np.isfinite(h).all() or not np.isfinite(v).all():
        return None
    first = int(np.argmin(h[:min(7,n-3)]))
    end = min(n,first+7)
    recent = h[first:end]
    delta = recent.max()-recent[0]
    rise = v[first+1:min(end,first+4)]
    info = (recent.max(),delta,np.mean(recent)-recent[0],rise.max(),
            np.mean(rise),np.median(np.sort(v)[:3]),np.max(h[6:]))
    return Evidence(response(reference[:n],q[:n]),tuple(map(float,info)))


class Trace:
    """Accumulate only observed sensor/receipt pairs, independent of evaluator duration."""
    def __init__(self):
        self.q,self.ref,self.gap,self.speed = [],[],[],[]
        self.valid = True
        self.expected = None

    def observe(self,obs,proposal,receipt):
        ok = (obs.valid and receipt.valid and receipt.ack is not None and
              obs.time<=receipt.ack<=obs.time+.050 and not (obs.hold or obs.resumed or
              receipt.hold or receipt.resumed))
        if self.expected is not None and np.max(abs(self.expected-np.asarray(obs.ref)))>.51*TICK:
            ok = False
        self.expected = np.array(receipt.issued)
        self.valid &= bool(ok)
        if proposal.enabled and self.valid and proposal.cue is not None and len(self.q)<15:
            self.q.append(np.asarray(obs.q)[1:4]/TICK)
            self.ref.append(np.asarray(obs.ref)[1:4]/TICK)
            self.gap.append(proposal.cue.height)
            self.speed.append(proposal.cue.speed)

    def finish(self):
        if self.valid:
            return encode(self.q,self.ref,self.gap,self.speed)
        return None


class Memory:
    """Causal predictive memory over joint response and rebound observations.

    Learned values compare expected utility on a future, independent drop.
    A read never consumes the score or environment identity of the current one.
    """
    MODES = ("carry","first","last","body","optics","scramble","frozen")
    def __init__(self,bank,mode="carry"):
        self.x = np.asarray(bank["features"],dtype=float)
        self.utility = np.asarray(bank["utility"],dtype=float)
        if (mode not in self.MODES or self.x.shape[:1]!=(3,) or self.x.ndim!=3
                or self.x.shape[2]!=WIDTH or self.utility.shape!=(self.x.shape[1],3)
                or not np.isfinite(self.utility).all() or not np.isfinite(self.x).all()):
            raise ValueError("Invalid experience")
        self.scale = np.maximum(np.std(self.x,axis=1),
                                np.r_[np.tile([.04,.04,.04,.04,.2],3),
                                      .008,.008,.005,.09,.07,.18,.01])
        if mode=="scramble":
            self.utility = self.utility[np.random.default_rng(196300).permutation(len(self.utility))]
        self.mode = mode
        self.belief = np.zeros(3)
        self.count = 0

    def choose(self):
        if not self.count:
            return 2
        return int(np.argmax(self.belief))

    def predict(self,motor,evidence):
        z = (self.x[motor]-evidence.values())/self.scale[motor]
        loss = np.minimum(z*z,9.)
        body = loss[:,:BODY].mean(axis=1)
        optics = loss[:,BODY:].mean(axis=1)
        distance = body if self.mode=="body" else optics if self.mode=="optics" else .45*body+.55*optics
        n = min(42,len(distance))
        idx = np.argpartition(distance,n-1)[:n]
        weights = np.exp(-3.5*(distance[idx]-distance[idx].min()))
        return weights@self.utility[idx]/weights.sum()

    def learn(self,motor,evidence):
        if (evidence is None or self.mode=="frozen" or (self.count and self.mode=="first")):
            return
        signal = self.predict(motor,evidence)
        rate = 1. if self.mode=="last" or not self.count else .58
        self.belief += rate*(signal-self.belief)
        self.count += 1

    def checkpoint(self):
        return dict(schema=1,mode=self.mode,count=self.count,belief=self.belief.tolist())

    def restore(self,data):
        if (data.get("schema")!=1 or self.mode!=data.get("mode") or
                type(data.get("count")) is not int or data["count"]<0):
            raise ValueError("Incompatible memory")
        value = np.array(data["belief"],dtype=float)
        if value.shape!=(SLOTS,) or not np.isfinite(value).all():
            raise ValueError("Invalid memory")
        self.count = data["count"]
        self.belief = value

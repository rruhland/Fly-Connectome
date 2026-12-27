"""CL1669. Relative height curvature and camera age during a completed flight."""
import numpy as np

from .grant_clock import labels

AGES = np.arange(10.,71.)
SCALES = dict(nominal=(20.,1.), small=(16.,1.), large=(24.,1.), inverted=(20.,-1.))


def residual(t, values):
    """Project away each flight's unknown height and velocity."""
    u = np.asarray(t,dtype=float)
    u = u-u.mean()
    if u@u <= 0:
        raise ValueError('Indistinguishable frame times')
    z = np.asarray(values,dtype=float)
    return z-z.mean(axis=-1,keepdims=True)-np.expand_dims((z@u)/(u@u),-1)*u


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def geometry(t, motion):
    """Calculate gravity in mm and subtract linear trends from encoder height."""
    t = np.asarray(t,dtype=float)
    reads,lift = map(np.asarray,motion)
    if (t.ndim!=1 or len(t)<3 or not np.all(np.diff(t)>0) or len(reads)<2
            or not np.all(np.diff(reads)>0) or not np.isfinite(lift).all()
            or t[0]-AGES[-1]<reads[0] or t[-1]-AGES[0]>reads[-1]):
        raise ValueError('Each age must use the same observations without extrapolation')
    paddle = np.interp(t[None,:]-AGES[:,None],reads,lift)
    gravity = 4905.*((t-t.mean())*.001)**2
    return residual(t,gravity),residual(t,paddle)


def witness(paddle):
    """Synthetic delays sharing a trajectory within a bounded RMS error.

    Each row is projected encoder height at a particular delay. Ball height
    and velocity can absorb any removed affine component. A measurement at
    the midpoint of the two projected curves is equally far from each.
    """
    a,b = paddle[0],paddle[-1]
    mid = (a+b)/2
    equal = rms(paddle-mid)
    separation = rms(a-b)
    assert abs(equal[0]-equal[-1])<1.e-8
    # Intrinsic uniqueness in a noiseless version of this same model.
    identified = [int(np.sum(rms(paddle-p)<1.e-8))==1 for p in (a,b)]
    return dict(separation=float(separation), tolerance=float(separation/2),
                ambiguous=bool(separation<=4.), unique=identified)


def fit(t,gap,motion):
    gravity,paddle = geometry(t,motion)
    shape = residual(t,gap)
    losses = {}
    for k,(scale,sign) in SCALES.items():
        err = gravity+scale*shape+sign*paddle
        losses[k] = (err*err).sum(1)
    null = float(rms(gravity+20.*shape))
    return losses,dict(witness=witness(paddle), stationary=null)


def best(loss):
    """Prefer the fixed clock in a tie, including before the first lesson."""
    return int(AGES[np.argmin(np.where(loss<=np.min(loss)+1.e-10,abs(AGES-40),np.inf))])


class Reader:
    """Aggregate only completed earlier offers when making an opening estimate."""
    def __init__(self):
        self.loss = {k:np.zeros_like(AGES) for k in SCALES}
        self.n = 0

    def predict(self):
        return {k:best(a) for k,a in self.loss.items()}

    def finish(self,points,motion):
        left,right = labels(points)
        if right is None:
            return dict(reason='missing_pair')
        stamps = [p for p in points if p.kept and left<p.stamp<right
                  and p.stamp-AGES[-1]>=motion[0][0] and p.stamp-AGES[0]<=motion[0][-1]]
        times = [p.stamp for p in stamps]
        if len(times)<3:
            return dict(reason='short',times=times)
        losses,info = fit(times,[p.gap for p in stamps],motion)
        for k,a in losses.items():
            self.loss[k] += a
        self.n += 1
        err = np.sqrt(losses['nominal']/len(times))
        return dict(info,times=times,local={k:best(v) for k,v in losses.items()},
                    minimum=float(err.min()),fixed=float(err[30]),
                    plausible=AGES[err<=2.].astype(int).tolist())


def final(reader):
    return dict(n=reader.n, pooled=reader.predict(),loss={k:v.tolist() for k,v in reader.loss.items()})

"""CL1968. Learn rate and timing sensitivities from a second observed rise."""
import numpy as np

from . import rebound_error as m


def active(ref,q,gap,speed):
    """Optical excursion and observed pitch changes at the next visible return.

    Gaps are relative to the moving face. The inferred turn is only a visual
    event. Require an ascent and crest, and do not label an absent event.
    """
    n,steps = gap.shape
    lane = np.arange(n)
    t = np.arange(steps)
    low = gap[:,:7].argmin(axis=1)
    up = (t>low[:,None]) & (t<=low[:,None]+7)
    high = np.where(up,gap,-np.inf).argmax(axis=1)
    down = (t>high[:,None]) & (t<=high[:,None]+6)
    bottom = np.where(down,gap,np.inf).argmin(axis=1)
    rise = (t>bottom[:,None]) & (t<=bottom[:,None]+6)
    peak = np.where(rise,gap,-np.inf).argmax(axis=1)
    after = t>peak[:,None]
    height = gap[lane,peak]-gap[lane,bottom]
    seen = ((high>low)&(bottom>high)&(peak>bottom)&
            (np.where(down,speed,np.inf).min(axis=1)<-.10)&
            (np.where(rise,speed,-np.inf).max(axis=1)>.12)&
            (np.where(after,speed,np.inf).min(axis=1)<-.07)&
            (gap[lane,bottom]<.073)&(height>.006)&(height<.190))
    # Compare the incoming and outgoing pitch progress around a delayed low.
    # A positive imbalance means more upward travel before the estimated low.
    axis = -np.array([.42,.33,.25])
    lift = q@axis
    by = np.maximum(0,bottom-2)
    early = .5*(lift[lane,by]-lift[lane,np.maximum(0,by-2)])
    late = .5*(lift[lane,bottom]-lift[lane,by])
    timing = (early-late)/4.
    error = (height-.050)/.025
    return np.stack([error,timing],axis=1).clip(-1.7,1.7),seen,height,bottom


WIDTH = 5
AXES = 3
TERMS = np.array([0,1,2,3,5,6,7,8])
SIZE = WIDTH*AXES*len(TERMS)


def summarize(ref,q,height,speed,normalized=False):
    base,valid,rise,impulse = m.encode(ref,q,height,speed,normalized=normalized)
    residual,seen,second,low = active(ref,q,height,speed)
    ok = seen & valid
    return base,valid,rise,impulse,residual,ok,second,low


def evolve(previous,updates,measurement,accepted,blend=.60):
    """Update coefficients after a completed, eligible error measurement."""
    amount = np.where(accepted,np.where(updates>0,blend,1.),0.)
    return previous+amount[:,None]*(measurement-previous),updates+accepted


def inputs(z,a):
    height,arm,tip = z.T
    error,timing = a.T
    lag = .7*arm+.3*tip
    # Preserve 0 when the second arc is missing. Separate direct and joint
    # timing correlations from a response shared with the prior optical rise.
    return np.stack([error,timing,error*timing,error*lag,timing*height],axis=1)


def modify(prior,base,gain,z,a):
    out = m.modify(prior,base,z)
    x = inputs(z,a)
    k = gain.reshape(-1,WIDTH,AXES,len(TERMS))
    delta = np.einsum("ni,nijk->njk",x,k)
    out.reshape(-1,AXES,m.rates.WIDTH)[:,:,TERMS] += delta
    return out


class Memory(m.Memory):
    """Retain the observed second rise separately from the earlier arc."""
    EXTRA = ("joint","reverse","without_height","without_phase","constant","all_wrong")

    def __init__(self,prior,change,gain,variant="joint"):
        if variant not in self.EXTRA:
            raise ValueError("Unknown second-response treatment")
        super().__init__(prior,change,"wrong" if variant=="all_wrong" else "carry")
        self.variant = variant
        self.gain = np.asarray(gain,dtype=float).copy()
        if self.gain.shape!=(SIZE,) or not np.isfinite(self.gain).all():
            raise ValueError("Invalid active correction")
        self.residual = np.zeros(2)
        self.seen = 0

    def weights(self):
        if self.count==0:
            return self.prior.copy()
        if self.variant=="constant":
            gain = self.gain.reshape(WIDTH,-1).copy()
            gain[1:] = 0.
            residual = np.array([1.,0.])
        else:
            gain = self.gain
            residual = self.residual
        return modify(self.prior,self.change,gain,self.state[None],residual[None])[0]

    def observe(self,base,signal):
        if base is None:
            return
        if signal is not None:
            value = np.asarray(signal,dtype=float).copy()
            if value.shape!=(2,) or not np.isfinite(value).all() or np.max(abs(value))>1.7:
                raise ValueError("Invalid second-response feedback")
            if self.variant in ("reverse","all_wrong"):
                value *= -1.
            elif self.variant=="without_height":
                value[0] = 0.
            elif self.variant=="without_phase":
                value[1] = 0.
            amount = .60 if self.seen else 1.
            self.residual += amount*(value-self.residual)
            self.seen += 1
        super().update(base)

    def save(self):
        return dict(super().save(),variant=self.variant,seen=self.seen,residual=self.residual.tolist())

    def restore(self,checkpoint):
        y = np.array(checkpoint["residual"],dtype=float)
        k = checkpoint["seen"]
        if (checkpoint["variant"]!=self.variant or type(k) is not int or k<0 or
                k>checkpoint["count"] or y.shape!=(2,) or not np.isfinite(y).all()
                or np.max(abs(y))>1.701):
            raise ValueError("Invalid second-response checkpoint")
        super().restore(checkpoint)
        self.residual,self.seen = y,k


def measurement(trace):
    if trace.finish() is None:
        return None
    y,seen,h,low = active(*(np.array([x]) for x in
                           (trace.ref,trace.q,trace.height,trace.velocity)))
    if not seen[0]:
        return None
    return dict(signal=y[0].tolist(),rise=float(h[0]),low=int(low[0]))

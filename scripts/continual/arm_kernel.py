"""Fit joint response kernels on issued movement, retrieve on new motion alone."""
from dataclasses import dataclass
import numpy as np

STEP = 360./4096.


@dataclass(frozen=True)
class Movement:
    # Rows are in encoder counts. u[k] issued just after q[k] and before q[k+1].
    u: np.ndarray
    q: np.ndarray
    initial: np.ndarray

    def __post_init__(self):
        if self.u.shape!=(len(self.u),3) or self.q.shape!=(len(self.u)+1,3) or self.initial.shape!=(3,):
            raise ValueError('Expected an initial target and successive commands bracketed by observations')
        if not all(np.isfinite(v).all() for v in (self.u,self.q,self.initial)):
            raise ValueError('Nonfinite command or encoder')

    def features(self):
        d = np.diff(self.u,axis=0,prepend=self.initial[None])
        x = np.lib.stride_tricks.sliding_window_view(np.pad(d,((7,0),(0,0))),8,axis=0)
        return x[:,:,::-1].copy(),np.diff(self.q,axis=0)


def lesson(m,initial):
    """Ridge towards the original Ready response using only one finished movement."""
    if m is None or not len(m.u):
        return None
    x,y = m.features()
    if not x.any():
        return None
    reg = 9.*np.eye(8)
    result = []
    for j,prior in enumerate(initial[:24].reshape(3,8)):
        a = x[:,j]
        result.append(prior+np.linalg.solve(a.T@a+reg,a.T@(y[:,j]-a@prior)))
    return np.stack(result)


def select(ready,bank):
    """Joint evidence from short preparation, with an explicit novel-response prior."""
    indices = [i for i,w in enumerate(bank) if w is not None]
    weights = np.zeros(len(bank))
    if not indices or ready is None:
        return weights
    x,y = ready.features()
    active = np.any(x!=0,axis=(1,2))
    if not active.any():
        return weights
    estimates = np.stack([bank[i] for i in indices])
    delta = np.einsum('tjk,njk->ntj',x[active],estimates)-y[active][None]
    # Quantized increment errors on three axes. Center the evidence on
    # a broad, unfamiliar response with RMS discrepancy .68 count.
    log_score = .5*np.sum(.68**2-delta**2,axis=(1,2))/.65**2
    offset = max(0.,log_score.max())
    likelihood = np.exp(log_score-offset)
    weights[indices] = likelihood/(likelihood.sum()+len(indices)*np.exp(-offset))
    return weights


def combine(initial,bank,weights):
    if len(bank)!=len(weights) or min(weights,default=0.)<0 or sum(weights)>1.+1.e-10:
        raise ValueError('Expected nonnegative weights with a possible remainder on new evidence')
    start = initial.copy()
    for x,w in zip(bank,weights,strict=True):
        if x is not None:
            start[:24] += w*(x.ravel()-initial[:24])
    return start


def predict(w,current,horizon):
    """Predicted displacement after issuing now. Later unknown updates assume hold."""
    if not 1<=horizon<=8:
        raise ValueError('Outside response support')
    return sum(np.sum(w[:,j:]*current[:,:8-j],axis=1) for j in range(horizon))


def errors(m,initial,update=True,steps=5):
    """One prediction at each of the first reads, then learn from the next encoder."""
    x,y = m.features()
    w = initial[:24].copy().reshape(3,8)
    P = initial[24:].copy().reshape(24,24)*STEP**2
    results = []
    for k in range(min(len(y),steps)):
        forecasts = [predict(w,x[k],h) for h in (1,2,3)]
        results.append([None if k+h>=len(m.q) else float(np.mean(abs(estimate-(m.q[k+h]-m.q[k]))))
                        for h,estimate in enumerate(forecasts,1)])
        if update:
            for j in range(3):
                z = np.zeros(24)
                z[j*8:j*8+8] = x[k,j]
                gain = P@z
                d = gain/(1.+gain@z)
                w.ravel()[:] += d*(y[k,j]-z@w.ravel())
                P -= np.outer(d,gain)
    return results

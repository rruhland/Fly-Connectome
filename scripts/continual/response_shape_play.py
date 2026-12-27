"""Causal rate shaping to match a remembered arm to a reference response."""
import numpy as np


def design(reference,actual):
    """Rows index pitch joints, columns are causal velocity response taps."""
    if np.shape(reference)!=(3,8) or np.shape(actual)!=(3,8):
        raise ValueError("Expected three eight-tap responses")
    if not np.isfinite([reference,actual]).all():
        raise ValueError("Non-finite response")
    # A filtered rate d[t] + sum c_i (d[t-i] - d[t-i-1]) has DC gain one.
    # Fit 3 transient coefficients by regularized regression in impulse space.
    diff = -np.diff(np.eye(4),axis=0).T
    system = np.stack([np.pad(actual,((0,0),(i,3-i))) for i in range(4)],axis=2)
    x = system@diff
    y = np.pad(reference-actual,((0,0),(0,3)))
    w = np.stack([np.linalg.solve(a.T@a+.15*np.eye(3),a.T@b)
                  for a,b in zip(x,y,strict=True)])
    return np.clip(w,-.5,.5)


def shape(requests,w):
    """Filter a sequence without saturation, for inspection and verification."""
    if np.shape(w)!=(3,3) or np.ndim(requests)!=2 or np.shape(requests)[1]!=3:
        raise ValueError("Expected a sequence of three joint rates and a 3 by 3 transient")
    x = np.pad(requests,((3,0),(0,0)))
    return requests+sum((x[i:i+len(requests)]-x[i-1:i-1+len(requests)])*w[:,3-i]
                        for i in range(1,4))


def impulse(state):
    return state[:24].reshape(3,8)


def grade(m,reference,ordinary):
    if m is None or not len(m.u):
        return None
    x,_ = ordinary.features()
    _,y = m.features()
    response = np.sum(x*impulse(reference)[None],axis=2)
    return dict(early=np.abs(y[:5]-response[:5]).mean(),all=np.abs(y-response).mean(),
                pair=np.abs(y[1:6]+y[:5]-response[1:6]-response[:5]).mean() if len(y)>=6 else None)

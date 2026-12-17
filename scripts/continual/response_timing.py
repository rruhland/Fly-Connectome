"""CL408. Estimate progress from the movement of actual encoders."""
import numpy as np
from . import velocity_stream as stream,drive_observer as sensor

CUT = 6
ROLES = ('visual','current','carry','prior','simple','reverse','constant','fixed','body')


def features(x):
    # Independent examples for each joint and interval. The same coefficients
    # apply across all axes. The only input is the public motion history.
    v = np.diff(x,axis=0,prepend=x[:1])/.04
    lags = np.stack([np.roll(v,j,axis=0) for j in range(3)],axis=-1)
    lags[:2] = 0
    return np.concatenate([lags,np.tanh(2*lags),lags*abs(lags)],axis=-1)


def fit(examples):
    a = np.eye(9)*.2
    b = np.zeros(9)
    for q,ref in examples:
        x = sensor.encoder(q)
        phi = features(x)[3:].reshape(-1,9)
        a += phi.T@phi
        b += phi.T@((ref[3:]-x[3:])/.04).ravel()
    return np.linalg.solve(a,b)


def evidence(coef,limits,q,issued):
    assert q.shape==(CUT+1,5) and issued.shape==(CUT,5)
    stride,lo,hi = limits[:,:5]
    ref = [q[0]]
    for u in issued:
        ref.append(np.clip(ref[-1]+stride*u,lo,hi))
    ref = np.stack(ref)
    rate = (ref[3:]-ref[:-3])/3.
    predicted = q[3:]+.04*(features(q)[3:]@coef)
    simple = q[3:]+2.*np.diff(q,axis=0)[2:]
    energy = .0002+np.sum(rate**2)
    return np.array([np.sum((ref[3:]-p)*rate)/energy for p in (predicted,simple)]).clip(-1.,4.)


def estimate(old,z):
    # Gradually forget old errors and favor new evidence under abrupt change.
    if old is None:
        return float(z)
    weight = .75/(1.+((old-z)/.8)**2)
    return float(weight*old+(1.-weight)*z)


def read(observer,train,packets,sign,correct):
    p = stream.START
    commands,log = [],[]
    for i,x in enumerate(packets[:11] if correct else packets[:1]):
        if i:
            p = stream.step(p,stream.measure(packets[i-1],x))
        first = packets[0].copy()
        g = float(np.exp(p@stream.GRID)) if correct else 1.
        first[3:] *= g
        f = observer.predict(*stream.cam.features(first))
        commands.append(stream.motor.recall(*train,np.r_[f,sign],'small'))
        log.append(g)
    return np.stack(commands),log


def issue(predictions,lead):
    # At each tick use only the last available prediction. Look up a later
    # component of that prediction, never a forecast from a later packet.
    u = np.empty((46,5))
    total = np.zeros(5)
    for i in range(46):
        rates = predictions[min(i,len(predictions)-1)]
        x = i if i<CUT else np.clip(i+lead,0.,45.)
        j = int(x)
        a = x-j
        previous = rates[:j].sum(axis=0)+a*rates[j]
        rate = (1.-a)*rates[j]+a*rates[min(j+1,45)]
        u[i] = np.clip(rate+.25*(previous-total),-.8,.8)
        total += u[i]
    return u


def choices(coef,limits,predictions,prefix,q,history):
    body,visual = predictions
    direct,corrected = prefix
    z,simple = evidence(coef,limits,q[1],corrected[:CUT])
    z2,_ = evidence(coef,limits,q[0],direct[:CUT])
    carry = estimate(history,z)
    lead = [0.,z,carry,0. if history is None else history,simple,-z,2.,0.,z2]
    commands = np.stack([issue(body if k in ('fixed','body') else visual,l) for k,l in zip(ROLES,lead,strict=True)])
    return commands,lead

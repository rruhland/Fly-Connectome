"""CL1921. Predict delivered velocity when the known direct movement continues."""
from dataclasses import dataclass, field
import numpy as np

from . import contact_response as observer, phase_motor, third_cycle_distill as mixed

ROLES = ("rehearsal","mixed")
RULES = ("hold","coast","policy","other","rigid","latest","clock","residual")


def extend(e,role,weights,kernel):
    """Conditional public rate estimates only, never issued to the actuator."""
    start = len(e.u)-1
    count = 5
    horizon = 30.*(e.req.motor-e.reads[-1][0])+start
    if role in ROLES:
        basis = mixed.basis if role=="mixed" else phase_motor.features
        phi = basis(start+count,horizon)[start:]
        width = phi.shape[1]
        w = weights[role]
        body = np.clip((kernel[:,:3].sum(1)-.45)/.32,-1.5,1.5)
        raw = (phi@w[:width])[:,None]+np.outer(phi@w[width:2*width],body)
        if role=="rehearsal":
            error = np.clip((e.u[-1]-e.q[-1])/16.,-2.,2.)
            raw += w[-1]*np.outer(phi.sum(1),error)
    elif role=="coast":
        raw = np.tile(e.u[-1]-e.u[-2],(count,1))
    else:
        raise ValueError("Unknown movement")
    lo = np.maximum(e.u[0],0.)-34.
    hi = np.minimum(e.u[0],0.)+34.
    def room(left):
        return np.minimum(left,np.floor((left+4.)/2.))
    v = e.u[-1]-e.u[-2]
    x = e.u[-1].copy()
    out = []
    for j,r in enumerate(raw):
        slew = 7. if start+j<horizon else 4.
        lower = np.maximum(np.maximum(v-slew,-8.),-room(x-lo))
        upper = np.minimum(np.minimum(v+slew,8.),room(hi-x))
        if (lower>upper).any():
            raise ValueError("Infeasible projected slew")
        v = np.clip(np.floor(r+.5),lower,upper)
        x = x+v
        out.append(x)
    return np.array(out)


def predict(e,at,body,face,extension):
    """Only known intervals can substitute their encoder records."""
    u = np.vstack((e.u,extension))
    du = np.diff(u,axis=0)
    pred = np.column_stack([np.convolve(x,w) for x,w in zip(du.T,body,strict=True)])
    pred[:len(e.u)-1] = np.diff(e.q[1:],axis=0)
    speed = np.convolve(pred@observer.blade.SCALE,face)
    t = 30.*(at-e.reads[-1][0])+len(e.u)-1
    return float(np.interp(t,np.arange(len(speed))+.5,speed,left=0.,right=0.))


def visible_speed(views):
    arc = observer.low_return.arc_credit
    frames = arc.sight(views)
    lows = arc.lows(frames)
    if len(lows)>=2:
        v = arc.blade(frames,lows[1])
        if v is not None and abs(v)<=.75:
            return 1000.*v


@dataclass
class Memory:
    prior: observer.Memory = field(default_factory=observer.Memory)
    bias: list = field(default_factory=list)

    def estimate(self,e,ready,offset,role,weights):
        if e is None:
            return None,None
        baseline = self.prior.predict(e,ready,offset)
        current = observer.Fit()
        current.learn(e)
        carry = self.prior.history.add(current)
        recent = self.prior.latest.add(current)
        body,face = carry.joint.estimate(ready),carry.face.response()
        soon = baseline["times"]["adjusted"]
        continuation = extend(e,role,weights,body)
        other = ROLES[1-ROLES.index(role)]
        latest = recent.joint.estimate(ready)
        main = predict(e,soon,body,face,continuation)
        estimates = dict(hold=baseline["speeds"]["carry"],
                         policy=main,
                         other=predict(e,soon,body,face,extend(e,other,weights,body)),
                         coast=predict(e,soon,body,face,extend(e,"coast",weights,body)),
                         rigid=predict(e,soon,body,observer.blade.RIGID,continuation),
                         latest=predict(e,soon,latest,recent.face.response(),extend(e,role,weights,latest)),
                         clock=predict(e,baseline["times"]["clock"],body,face,continuation),
                         residual=main+(np.mean(self.bias) if self.bias else 0.))
        return dict(baseline,speeds=estimates,n=len(self.bias)),(body,face,continuation)

    def update(self,e,decision):
        if e and decision:
            v = visible_speed(e.views)
            if v is not None:
                self.bias.append(np.clip(v-decision["speeds"]["policy"],-200.,200.))
        self.prior.update(e)

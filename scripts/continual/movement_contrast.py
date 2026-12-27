"""CL1933. Conditional travel difference of two available motions, public prefix only."""
import numpy as np

from . import contact_response as actor, contact_response_rates as rates

READS = np.array([-1.,1.,2.,3.,4.])
MODELS = ("zero","carry","rigid","latest","misleading","five")
NAMES = ("impact","recovery2","recovery3","recovery4")


def extend(e,role,weights,kernel,n=9):
    """CL1921's fixed body readout, with extra queries to cover recovery."""
    if role not in rates.ROLES or n<5:
        raise ValueError("Need a known movement and at least five reads")
    start = len(e.u)-1
    horizon = 30.*(e.req.motor-e.reads[-1][0])+start
    basis = rates.mixed.basis if role=="mixed" else rates.phase_motor.features
    phi = basis(start+n,horizon)[start:]
    width = phi.shape[1]
    w = weights[role]
    body = np.clip((kernel[:,:3].sum(1)-.45)/.32,-1.5,1.5)
    raw = (phi@w[:width])[:,None]+np.outer(phi@w[width:2*width],body)
    if role=="rehearsal":
        error = np.clip((e.u[-1]-e.q[-1])/16.,-2.,2.)
        raw += w[-1]*np.outer(phi.sum(1),error)
    lo,hi = np.maximum(e.u[0],0.)-34.,np.minimum(e.u[0],0.)+34.
    def room(left):
        return np.minimum(left,np.floor((left+4.)/2.))
    v,x = e.u[-1]-e.u[-2],e.u[-1].copy()
    out = []
    for j,r in enumerate(raw):
        slew = 7. if start+j<horizon else 4.
        lower = np.maximum(np.maximum(v-slew,-8.),-room(x-lo))
        upper = np.minimum(np.minimum(v+slew,8.),room(hi-x))
        if (lower>upper).any():
            raise ValueError("Infeasible rate projection")
        v = np.clip(np.floor(r+.5),lower,upper)
        x = x+v
        out.append(x)
    out = np.array(out)
    np.testing.assert_array_equal(out[:5],rates.extend(e,role,weights,kernel))
    return out


def windows(z):
    """Signed travel through the return, then from the end of that interval."""
    return np.r_[z[1]-z[0],z[2:]-z[1]]


def difference(commands,body,face,t):
    # Past movements are common. Incoming actuator and optical histories cancel.
    delta = np.diff(commands[1]-commands[0],axis=0,prepend=np.zeros((1,3)))
    dq = np.stack([np.convolve(v,k) for v,k in zip(delta.T,body,strict=True)],axis=1)
    dz = np.convolve(dq@actor.blade.SCALE/30.,face)
    z = np.r_[0.,np.cumsum(dz)]
    pos = np.interp(t,np.arange(len(z)),z)
    v = np.interp(t[0]+1.,np.arange(len(dz))+.5,dz*30.,left=0.,right=0.)
    return dict(travel=windows(pos),speed=v,position=pos)


class Observer:
    def __init__(self):
        self.history = actor.Memory()

    def update(self,complete):
        self.history.update(complete)

    def forecast(self,e,ready,offset,weights):
        if e is None:
            return
        now = e.req.at
        at = e.req.original+.040-e.age+offset
        t = 30.*(at-now)+READS
        current = actor.Fit()
        current.learn(e)
        full = self.history.history.add(current)
        recent = self.history.latest.add(current)
        wrong = self.history.history.add(current)
        # Reflect only the old observations' deviations from the rigid reference.
        rigid = actor.blade.RIGID
        prior = self.history.history.face
        wrong.face.drive += 2.*(prior.mass@rigid-prior.drive)
        results = {}
        for name,fitted in (("carry",full),("latest",recent),("misleading",wrong)):
            body = fitted.joint.estimate(ready)
            face = fitted.face.response()
            trial = np.stack([extend(e,k,weights,body) for k in rates.ROLES])
            results[name] = dict(difference(trial,body,face,t),commands=trial)
            if name=="carry":
                results["rigid"] = difference(trial,body,rigid,t)
                results["five"] = difference(trial[:,:5],body,face,t)
                results["zero"] = dict(travel=np.zeros(4),speed=0.,position=np.zeros(5))
        return dict(now=now,at=at,times=at+READS/30.,ticks=t,models=results)

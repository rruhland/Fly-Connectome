"""CL2094. A direct joint-rate residual for an ongoing public movement."""
import numpy as np

from . import rally_contact94 as model


def effect(body,target):
    """Acquisition only. Local differential responses of the learned optical model."""
    a = body[0].tangent(np.asarray(target["q"]))
    frame = target["frame"]
    b = frame@a[:3]
    # Give a higher cost to changing face angle and depth than to tangential error.
    m = np.vstack((b[:2],1.7*b[2],.35*a[3:],.065*np.eye(5)))
    return np.linalg.solve(m.T@m,b[:2].T)


def learn(bank,body,public):
    prefix = model.views(body,**public).get("closure")
    if prefix is None:
        return False
    target = model.label(body,public["x"],public["q"])
    if target is None:
        return False
    key,sign = model.key(body,prefix)
    axes = np.array([sign,1.,1.,1.,sign])
    y = np.clip(target["error"]*[sign,1.],-.18,.18)
    matrix = axes[:,None]*effect(body,target)*[sign,1.]
    bank.add(key,np.r_[y,matrix.ravel()])
    return True


def direct(body,bank,state):
    key,sign = model.key(body,state)
    pred = bank.predict(key)
    error = pred[:2]*[sign,1.]
    axes = np.array([sign,1.,1.,1.,sign])
    response = axes[:,None]*pred[2:].reshape(5,2)*[sign,1.]
    return error,response


def smooth(t):
    v = np.clip(t,0.,1.)
    return v*v*(3.-2.*v)


def move(error,response,h,amount):
    radius = np.linalg.norm(error)
    if radius<=.050:
        return np.zeros((1,5))
    length = min(4.5,max(2.,h-4.))
    strength = amount*smooth((radius-.050)/.026)
    change = response@(strength*error/radius)
    change *= min(1.,.10/max(abs(change)))
    t = np.arange(25)
    multiplier = smooth(t/length)-smooth((t-h-3.)/8.)
    return np.diff(multiplier)[:,None]*change


class Stroke:
    def __init__(self,body,bank,limits,forecast,amount):
        self.body,self.bank,self.limits = body,bank,limits
        self.forecast = np.asarray(forecast)
        self.amount = amount
        self.x,self.q,self.ref = [],[],[]
        self.info = None
        self.delta = None
        self.t = 0

    def step(self,x,q,ref,u):
        """One current baseline command arrives at a time. No forecast of future actions."""
        k = self.t
        self.t += 1
        if self.info is None:
            self.x.append(x)
            self.q.append(np.asarray(q[:5]).copy())
            self.ref.append(np.asarray(ref[:5]).copy())
            if k>=4:
                s = model.read(self.body,self.forecast,self.x,self.q,self.ref,k)
                if model.trigger("closure",k,s["h"],self.forecast):
                    e,w = direct(self.body,self.bank,s)
                    self.delta = move(e,w,s["h"],self.amount)
                    self.info = dict(at=k,h=s["h"],estimate=e,
                                     active=bool(self.delta.any()),horizon=len(self.delta))
        if self.info is not None:
            j = k-self.info["at"]
            if j < len(self.delta) and self.info["active"]:
                return np.clip(u+self.delta[j]/self.limits[0],-.8,.8)
        return u

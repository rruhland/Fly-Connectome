"""CL2094. One learned rate correction projected onto two smooth phases."""
from pathlib import Path
import numpy as np

from . import rally_contact94 as model
from . import rally_contact94_live as static

MODEL = Path("artifacts/cl2094_rally_contact/motor.npz")


def load(files):
    files.update((MODEL,Path(__file__),Path(model.__file__),Path(static.__file__)))
    result = model.Map()
    with np.load(MODEL) as data:
        result.keys = data["keys"]
        result.values = data["values"]
    if result.values.shape!=(len(result.keys),53) or not np.isfinite(result.values).all():
        raise ValueError("invalid contact coefficients")
    return result


def read(bank,body,state):
    key,sign = model.key(body,state)
    direct = bank.predict(key)
    axes = np.tile([sign,1.,1.,1.,sign],2)
    flip = np.array([sign,1.,sign,1.,1.])
    response = direct[3:].reshape(10,5)*axes[:,None]*flip
    return direct[:3]*flip[2:],response


def pulse(z):
    t = np.arange(22)
    end = static.smooth((t-12.)/8.)
    a = static.smooth(t/4.)-end
    b = static.smooth((t-4.)/6.)-end
    return np.diff(np.column_stack((a,b)),axis=0)@z.reshape(2,5)


def drive(error,departure,matrix,pace):
    radius = np.linalg.norm(error)
    strength = static.smooth((radius-.050)/.026)
    desired = np.r_[.035*error/max(.050,radius),pace*np.clip(departure,-.85,.85)]
    z = matrix@desired
    z *= strength/max(1.,abs(z).max()/.080,np.linalg.norm(z)/.125)
    return pulse(z)


class Stroke(static.Stroke):
    def __init__(self,*args,effects):
        super().__init__(*args)
        self.effects = effects

    def step(self,x,q,ref,u):
        k = self.t
        self.t += 1
        if self.info is None:
            self.x.append(x)
            self.q.append(np.array(q[:5]))
            self.ref.append(np.array(ref[:5]))
            if k>=4:
                s = model.read(self.body,self.forecast,self.x,self.q,self.ref,k)
                if model.trigger("closure",k,s["h"],self.forecast):
                    e,_ = static.direct(self.body,self.bank,s)
                    departure,matrix = read(self.effects,self.body,s)
                    self.delta = drive(e,departure,matrix,self.amount)
                    self.info = dict(at=k,h=s["h"],estimate=e,departure=departure,
                                     active=bool(self.delta.any()),horizon=len(self.delta))
        if self.info is not None:
            j = k-self.info["at"]
            if j<len(self.delta) and self.info["active"]:
                return np.clip(u+self.delta[j]/self.limits[0],-.8,.8)
        return u

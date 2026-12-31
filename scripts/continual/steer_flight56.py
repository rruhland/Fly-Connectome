"""CL2056. Public shifts of direct pitch feedback with learned sideways context."""
import numpy as np
from . import edge_return as base

FEATURES = 9
DIM = 3*FEATURES


def shift(parameters,prior,offset,drift,gap,speed,q):
    """Return desired equilibrium displacements, in encoder counts."""
    z = np.clip((gap-.065)/.100,-1.,1.5)
    v = np.clip(speed/1.4,-1.5,1.5)
    x = np.clip(offset/.045,-1.8,1.8)
    dx = np.clip(drift/.16,-1.8,1.8)
    pitch = np.clip(q.mean(axis=1)/15.,-1.8,1.8)
    remembered = np.asarray(prior)
    # Lateral features vanish in the absence of their own measurement.
    context = np.column_stack([x,dx,x*v,dx*z,remembered,remembered*v,
                               remembered*z,remembered*pitch,remembered*abs(v)])
    law = np.asarray(parameters).reshape(-1,FEATURES,3)
    displacement = np.sum(context[:,:,None]*law,axis=1)
    return 24.*np.tanh(displacement/24.)


class Frame(base.Frame):
    def __init__(self,parameters,drift):
        self.parameters = np.asarray(parameters,dtype=float)
        self.prior = np.atleast_1d(np.asarray(drift,dtype=float))
        if (self.parameters.shape not in ((DIM,),(len(self.prior),DIM)) or self.prior.ndim!=1 or
                not np.isfinite(self.prior).all() or not np.isfinite(self.parameters).all()
                or abs(self.prior).max()>2.001):
            raise ValueError("Invalid public steering readout")
        super().__init__(len(self.prior),"follow","side")
        self.offset = None

    def read(self,tilt,lateral,velocity,fresh):
        self.offset = lateral
        return super().read(tilt,lateral,velocity,fresh)

    def rates(self,w,ref,rate,q,dq,gap,speed,goal,active):
        if self.offset is None:
            raise RuntimeError("Read camera input first")
        change = shift(self.parameters,self.prior,self.offset,self.drift,gap,speed,q)
        return super().rates(w,ref,rate,q,dq,gap,speed,goal+change,active)

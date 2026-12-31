"""CL2062. Integer redistributions preserving the requested pitch sum at this read."""
import numpy as np
from . import steer_flight56 as lateral, field_rates as motor

FEATURES = 15
DIM = FEATURES*2


def proposal(params,prior,gap,speed,ref,rate,q,dq,ordinary):
    z = (gap-.065)/.10
    v = speed/1.4
    history = np.asarray(prior)
    x = np.column_stack((np.ones_like(z),z,v,abs(v),
          ref.mean(1)/18.,(ref-q).mean(1)/10.,rate.mean(1)/5.,dq.mean(1)/5.,
          ordinary.mean(1)/5.,(ordinary[:,1]-ordinary[:,2])/8.,
          ref[:,1]/30.,ref[:,2]/30.,history,history*v,abs(history))).clip(-2.,2.)
    w = np.asarray(params).reshape(-1,FEATURES,2)
    desired = (x[:,:,None]*w).sum(1)
    return np.rint(4.*np.tanh(desired/4.))


def redistribute(ordinary,ref,rate,want):
    """A count removed from one joint goes to the wrist on this same read."""
    low = motor.bound(-100.,ref,rate)
    high = motor.bound(100.,ref,rate)
    result = ordinary.copy()
    for k,joint in enumerate((1,0)):
        lower = np.maximum(result[:,joint]-high[:,joint],low[:,2]-result[:,2])
        upper = np.minimum(result[:,joint]-low[:,joint],high[:,2]-result[:,2])
        transfer = np.clip(want[:,k],lower,upper)
        result[:,joint] -= transfer
        result[:,2] += transfer
    return result


class Frame(lateral.Frame):
    def __init__(self,steer,prior,params):
        super().__init__(steer,prior)
        self.lift = np.asarray(params,float)
        if self.lift.shape not in ((DIM,),(len(self.prior),DIM)) or not np.isfinite(self.lift).all():
            raise ValueError("Invalid pitch redistribution")
        self.uncorrected = None

    def rates(self,w,ref,rate,q,dq,gap,speed,goal,active):
        old = super().rates(w,ref,rate,q,dq,gap,speed,goal,active)
        self.uncorrected = old
        desired = proposal(self.lift,self.prior,gap,speed,ref,rate,q,dq,old)
        new = redistribute(old,ref,rate,desired)
        return np.where(active[:,None],new,old)

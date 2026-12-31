"""Direct preparation in measured pitch coordinates. NumPy and public inputs only."""
import numpy as np

ROLES=("carry","neutral","first","opposite","requested","without_inverse")


class Memory:
    """One installation. No grade, contact flag, simulator, task ID or action search."""
    def __init__(self,parameters,role="carry"):
        if role not in ROLES:
            raise ValueError("unknown role")
        self.role=role
        self.response=np.asarray(parameters["response"],float)
        self.readout=np.asarray(parameters["readout"],float)
        self.shortfall=np.asarray(parameters["shortfall"],float)
        for x,s in ((self.response,(4,)),(self.readout,(3,3)),(self.shortfall,(2,3))):
            if x.shape!=s or not np.isfinite(x).all():
                raise ValueError("invalid practice")
        self.n=0
        self.incoming=self.extra=0.
        self.error=np.zeros((2,3))
        self.count=np.zeros((2,3))

    def save(self):
        return [self.n,self.incoming,self.extra,self.error.tolist(),self.count.tolist()]

    def state(self):
        return np.array([1.,np.tanh(self.extra/(.12*(self.n+.20))),
                           self.incoming/(.07*(self.n+.9))])

    def predict(self):
        if self.n==0:
            return np.zeros(3)
        return self.readout@self.state()

    def propose(self):
        want=self.predict()
        if self.role not in ("without_inverse","requested"):
            # Small target changes may not overcome a dead band. Pool the prior
            # and observed offset error only for changes of the same sign.
            gain=(.8*self.shortfall+self.error)/(.8+self.count)
            offset=np.where(want<0.,gain[0],gain[1])
            want+=np.clip(offset,-5.,5.)*np.minimum(abs(want)/4.,1.)
        return np.rint(np.clip(want,-16.,16.)).astype(int)

    def receive(self,evidence,posture,*,practice=False):
        if (evidence is None or self.role=="neutral" or self.role=="first" and self.n):
            return False
        e=np.asarray(evidence,float)
        if (e.shape!=(11,) or not np.isfinite(e).all() or abs(e[0])>=1. or abs(e[1])>=1.5
               or np.any(abs(e[5:])>34.) or not np.array_equal(e[5:],np.rint(e[5:]))):
            return False
        if (not np.array_equal(e[8:],posture) or not practice and
              not np.array_equal(posture,self.propose())):
            raise ValueError("unconfirmed reference")
        actual=e[5:8]
        if self.role=="requested":
            actual=e[8:]
        extra=e[1]-float(self.response@np.r_[e[0],actual])
        self.incoming+=float(np.clip(e[0],-.3,.3))
        self.extra+=float(np.clip(extra,-.45,.45))*(-1 if self.role=="opposite" else 1)
        self.n+=1
        supported=np.array([e[8:]<=-2,e[8:]>=2])
        self.error+=np.clip(e[8:]-actual,-7.,7.)*supported
        self.count+=supported
        return True

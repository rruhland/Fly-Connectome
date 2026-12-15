"""CL146. Learn a shared optical action response with a recent error estimate."""
import numpy as np

ROLES = ('carry','frozen','reset','wins','faults','first','reverse','cold','turn','simple','zero')


class Aim:
    """A public forecast in, a discrete wrist roll out. No evaluator input."""
    def __init__(self,role):
        assert role in ROLES
        self.role = role
        self.gram = np.eye(5)*.5
        self.rhs = np.zeros(5)
        self.bias = 0.

    @staticmethod
    def features(forecast):
        x,h,_,vx,_,_ = forecast
        return np.clip([1.,x/.25,(h-1.05)/.1,vx],-2.,2.)

    def fit(self,forecast,dose,y):
        if np.isfinite(y):
            v = np.append(self.features(forecast),dose)
            self.gram += np.outer(v,v)
            self.rhs += v*np.clip(y,-1.25,1.25)

    def predict(self,forecast):
        if self.role=='simple':
            return -2*forecast[0],.30
        c = np.linalg.solve(self.gram,self.rhs)
        return self.features(forecast)@c[:4],c[4]

    def choose(self,forecast,goal):
        if self.role=='turn':
            return goal
        if self.role=='zero':
            return 0
        base,gain = self.predict(forecast)
        return min((0,-1,1),key=lambda r:abs(base+self.bias+gain*r-.27*goal))

    def feedback(self,forecast,dose,y,legal):
        if self.role in ('zero','turn','frozen') or not np.isfinite(y):
            return
        if (self.role=='wins' and not legal) or (self.role=='faults' and legal):
            return
        base,gain = self.predict(forecast)
        error = np.clip(y,-1.25,1.25)-base-gain*dose
        if self.role=='cold':
            self.fit(forecast,dose,y-self.bias)
        if self.role=='reverse':
            error = -error
        self.bias = .35*self.bias+.65*np.clip(error,-.45,.45)

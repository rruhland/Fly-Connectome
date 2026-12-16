"""Per-cycle five-axis control from a direction request and recent movement."""
import numpy as np

ROLES = ('student','reverse','no_encoder','geometry','continue','roll','teacher')
OPTIONS = tuple((k,s) for k in ROLES for s in (-1,1))


def project(arm,ref,trend,remaining,offset,limits):
    """Estimate where the reference will take the face, allowing two ticks of lag."""
    _,lo,hi = limits[:,:5]
    endpoint = np.clip(ref+(remaining-2)*trend,lo,hi)
    endpoint[4] += offset
    pose = arm.pose(endpoint)[0]
    orientation = 1 if pose[4]>=0 else -1
    return pose[3:]*orientation,arm.tangent(endpoint)[3:]*orientation


def features(arm,q,ref,trend,remaining,offset,limits,goal,encoder):
    n,j = project(arm,ref,trend,remaining,offset,limits)
    residual = goal-(goal@n)*n
    effect = j.T@np.linalg.solve(j@j.T+.01*np.eye(3),residual)
    speed = trend/.04
    slack = (ref-q)/.12 if encoder else np.zeros(5)
    x = np.r_[1.,remaining/5,speed,slack,ref/2,effect/.06,residual/.08,
              np.outer(speed,residual/.08).ravel()]
    return x,effect


def sample(arm,limits,q,refs,step,trend,offset,goal,encoder):
    x,_ = features(arm,q,refs[step],trend,5-step,offset,limits,goal,encoder)
    k = min(3,len(refs)-1-step)
    stride,lo,hi = limits[:,:5]
    base = np.clip(refs[step]+k*trend,lo,hi)
    return x,(refs[step+k]-base)/stride


def fit(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)


class Direct:
    def __init__(self,role,arm,limits,trend,offset,goal,coefficients):
        if role not in ROLES[:-1]:
            raise ValueError(role)
        self.role,self.arm,self.limits = role,arm,limits
        self.trend,self.offset,self.goal = trend,offset,goal
        self.w = coefficients.get(role)
        self.debt = np.array([0.,0.,0.,0.,-offset])

    def step(self,q,ref,remaining):
        stride,lo,hi = self.limits[:,:5]
        delta = self.trend
        if self.role=='roll':
            delta = delta+self.debt
        elif self.role!='continue':
            x,geometric = features(self.arm,q,ref,self.trend,remaining,self.offset,self.limits,
                                   self.goal,self.role!='no_encoder')
            delta = delta+(geometric if self.role=='geometry' else stride*(x@self.w))
        u = np.clip(delta/stride,-.8,.8)
        if self.role=='roll':
            self.debt += self.trend-u*stride
        return u

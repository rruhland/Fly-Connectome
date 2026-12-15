"""CL168. A small streaming collision model. Inputs describe the completed movement."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl168_local_response')


def vectors(arm,q,angle):
    q = q.copy()
    q[4] += angle
    normal = arm.pose(q)[0,3:]
    normal *= np.sign(normal[1])/np.linalg.norm(normal)
    tangent = arm.tangent(q)[3:,4]
    tangent -= (tangent@normal)*normal
    tangent /= np.linalg.norm(tangent)
    return np.stack([normal,tangent,np.cross(normal,tangent)])


class Stroke:
    def __init__(self,frame,incoming,surface,offset):
        self.frame = frame
        n = frame[0]
        self.incoming = incoming
        self.unit = n*((surface-incoming)@n)
        self.prior = incoming+1.935*self.unit
        self.bias = self.prior+[0.,.25,-.27]
        r = offset-(offset@n)*n
        def describe(basis,tilt):
            return np.r_[1.,basis@incoming/4,basis@surface/2,tilt,
                         basis@r/.06,(r@r)/.0036]
        self.local = describe(frame,frame[:,2])
        self.world = describe(np.eye(3),n)

    def features(self,world):
        return (self.world,np.eye(3)) if world else (self.local,self.frame)


class Response:
    def __init__(self,world=False):
        self.world = world
        self.inv = np.eye(14)/2.
        self.coef = np.zeros((14,3))
        self.last = np.zeros(3)
        self.xy = self.xx = 0.

    def predict(self,s):
        x,R = s.features(self.world)
        return s.prior+np.clip(x@self.coef,-1.,1.)@R

    def update(self,s,y):
        x,R = s.features(self.world)
        residual = R@(y-s.prior)
        self.last = residual
        self.xy += s.unit@(y-s.incoming)
        self.xx += s.unit@s.unit
        v = self.inv@x
        gain = v/(1.+v@x)
        self.inv -= np.outer(gain,v)
        self.coef += np.outer(gain,np.clip(residual,-1.,1.)-x@self.coef)

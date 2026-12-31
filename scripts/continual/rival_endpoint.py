"""CL1973. Motor transfer calibrated with public measured position, speed and errors."""
import numpy as np
from . import posture_reserve as front

NORMAL = np.array([.055,.05,.05,.06,.03,.012,.010,.010,.022,.010])


def mirror(f):
    return np.array([np.sign(f[0]),1.,1.,1.,np.sign(f[0])])


def features(f,ref,code):
    sym = mirror(f)
    return np.r_[code[:5]*sym,(code[:5]-ref)*sym,code[5:10]*sym,code[10],abs(f[0]),f[1]]


class Memory:
    def __init__(self,original,spread):
        self.old=front.Front(original["keys"],original["codes"])
        self.new=front.Front(spread["keys"],spread["codes"])
        rows = list(zip(spread["queries"],spread["references"],spread["original"],spread["errors"],strict=True))
        x = np.array([features(f,r,c) for f,r,c,_ in rows])
        y = np.array([e*np.tile(mirror(f),2) for f,_,_,e in rows])
        self.offset = np.median(y,axis=0)
        self.center = x.mean(0)
        self.scale = np.maximum(x.std(0),1.e-6)
        a = (x-self.center)/self.scale
        self.map = np.linalg.solve(a.T@a+28.*np.eye(a.shape[1]),a.T@(y-self.offset))

    def correction(self,f,ref,code,local):
        q = np.clip((features(f,ref,code)-self.center)/self.scale,-3.,3.)
        y = self.offset+(q@self.map if local else 0.)
        return np.clip(y,-NORMAL,NORMAL)*np.tile(mirror(f),2)

    def read(self,f,ref,support,local,weight,roll):
        z = self.old.code(f)
        if support:
            z += support*(self.new.code(f)-z)
        if weight:
            error = self.correction(f,ref,z,local)
            z[:5] -= error[:5]*weight
            z[5:10] -= error[5:]*.5*weight
        z[4] -= np.sign(f[0])*roll
        return z

    def issue(self,f,ref,limits,option):
        return front.approach(self.read(f,ref,*option),ref,limits,lag=1.5)

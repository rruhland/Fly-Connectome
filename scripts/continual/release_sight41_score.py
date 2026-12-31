"""CL2041. Public feature inference, independent of simulator and motion code."""
import numpy as np
from .release_sight41 import Observer


def candidate(evidence):
    shape = evidence["pair"]
    if shape is None or not shape["available"] or evidence["point"] is None:
        return False
    _,down,speed = evidence["point"]
    return evidence["paired"] or (.010<=down<=.14 and (speed is None or speed>.18))


def vector(shape,mode):
    x = np.asarray(shape["x"],dtype=float)
    if x.shape!=(2,28) or not np.isfinite(x).all() or mode not in ("both","side","wrist"):
        raise ValueError("Invalid two-camera descriptor")
    # Cap ratios for small apparent grasps. Keep current and prior contrasts.
    u = np.c_[x[:,:9],x[:,9:18]*.6,x[:,18:27].clip(0.,2.)*.35,x[:,27]]
    return (u.ravel() if mode=="both" else u[0 if mode=="side" else 1])


def kernel(x,y,width):
    if width==0.:
        return 1.+x@y.T
    return np.exp(-.5*((x[:,None,:]-y[None,:,:])**2).sum(axis=2)/(width**2))


class Readout:
    def __init__(self,spec):
        self.mode = spec["mode"]
        self.sites = np.asarray(spec["sites"])
        self.weights = np.asarray(spec["weights"])
        self.width = float(spec["width"])
        self.threshold = float(spec["threshold"])
        if (self.sites.ndim!=2 or self.sites.shape[1]!=(56 if self.mode=="both" else 28)
                or self.weights.shape!=(len(self.sites),) or not len(self.sites)
                or not np.isfinite(self.sites).all() or not np.isfinite(self.weights).all()
                or not np.isfinite([self.width,self.threshold]).all() or self.width<0.):
            raise ValueError("Invalid appearance readout")

    def score(self,e):
        if not candidate(e):
            return None
        x = vector(e["pair"],self.mode)
        return float(kernel(x[None],self.sites,self.width)[0]@self.weights)


class Evidence:
    """Only visible separation and a later consistency indicator."""
    def __init__(self,model):
        self.model = model
        self.origin = None

    def update(self,e):
        value = self.model.score(e)
        learned = value is not None and value>self.model.threshold
        consistent = False
        if e["point"] is not None:
            stamp,down,speed = e["point"]
            if self.origin is None and learned:
                self.origin = stamp,down
            if self.origin is not None and speed is not None:
                start,z = self.origin
                consistent = bool(.052<=stamp-start<=.16 and down>z
                                  and .86<=speed/np.sqrt(19.62*down)<=1.14)
        return dict(score=value,learned=learned,paired_learned=learned and e["paired"],
                    consistency=consistent)


class Public:
    def __init__(self,spec):
        self.camera = Observer()
        self.trace = Evidence(Readout(spec))

    def read(self,now,blade,frames,images):
        return self.trace.update(self.camera.read(now,blade,frames,images))

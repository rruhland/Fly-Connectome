"""CL277. Commit from past outgoing packets, write after seeing actual replies."""
import numpy as np
from . import shared_stroke as low

SCALES = np.array([.15,.35,.1,.6,.6,1.,.5,.5,.5,.5,.5])


def locate(onset):
    f = low.cam.flight(onset)[0]
    xyz = low.path.project(f,np.array([-1.28]))[0][0]
    return xyz[[0,2]]


def needs_motion(first,onset,legal):
    return (not legal and low.accept(first)
            and bool(np.all(abs(locate(onset)-[.21,.90])<=.12)))


def key(packet,reference):
    return np.r_[packet,reference[:5]]/SCALES


class Memory:
    def __init__(self,body=True):
        self.items = []
        self.width = 11 if body else 6

    def read(self,packet,reference,invert_last=False):
        if not self.items:
            return False,None,None
        x = key(packet,reference)[:self.width]
        values = np.stack([z for z,_ in self.items])
        dist = np.linalg.norm(values-x,axis=1)
        i = int(dist.argmin())
        value = self.items[i][1]
        if invert_last and i==len(dist)-1:
            value = not value
        return bool(dist[i]<=1.5 and value),i,float(dist[i])

    def observe(self,packet,reference,first,onset,legal):
        self.items.append((key(packet,reference)[:self.width],needs_motion(first,onset,legal)))

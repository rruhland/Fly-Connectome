"""CL449. Reconcile staggered sightings in world coordinates before triangulation."""
import numpy as np
from . import fast_white

ROLES = ('aligned','previous','outside','sync')


def sight(image):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    return _sight(image) or fast_white.white(image)


def ray(lens,ball):
    from scripts.experimental.tt1050_wrist import center
    vec = lens.ray(center(lens,ball))
    return np.stack([lens.eye,vec/np.linalg.norm(vec)])


def intersect(a,b):
    v,w = a[1],b[1]
    m = np.column_stack((v,-w))
    gains = np.linalg.lstsq(m,b[0]-a[0],rcond=None)[0]
    left,right = a[0]+v*gains[0],b[0]+w*gains[1]
    if gains.min()<=0 or np.linalg.norm(left-right)>.008:
        return None
    return .5*(left+right)


def estimate(lens,outer,wrist,k,role):
    from scripts.experimental.tt1061_wrist_bounce import monocular
    if outer is None:
        return None,'missing'
    offsets = {'aligned':(-1,1),'previous':(-1,),'sync':(0,),'outside':()}[role]
    mates = [wrist.get(k+i) for i in offsets]
    if mates and all(m is not None for m in mates):
        pos = intersect(ray(lens,outer),np.mean(mates,axis=0))
        if pos is not None:
            return pos,'both'
    return monocular(lens,outer),'outside'

"""CL179. Incremental cross-modal teaching from public RGB coordinates."""
import numpy as np
from scipy.ndimage import label, find_objects


def boxes(binary, x, y):
    h,w = binary.shape
    a = np.pad(binary, ((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    regions = []
    for r in (1,3,6,12):
        left, right = np.maximum(x-r,0), np.minimum(x+r+1,w)
        top, bottom = np.maximum(y-r,0), np.minimum(y+r+1,h)
        regions.append(a[bottom,right]-a[top,right]-a[bottom,left]+a[top,left])
    return np.column_stack(regions)


def patches(events):
    """One location per small eight-connected component. No absolute coordinates in features."""
    items = []
    for sign in (1,-1):
        labels,n = label(events==sign, np.ones((3,3)))
        area = np.bincount(labels.ravel(), minlength=n+1)
        for i,(ys,xs) in enumerate(find_objects(labels),1):
            h,w = ys.stop-ys.start, xs.stop-xs.start
            if max(w,h)<=14:
                items.append(((xs.start+xs.stop-1)//2,(ys.start+ys.stop-1)//2,sign,area[i],w,h))
    if not items:
        return np.empty((0,2),int), None, None
    x,y,s,a,w,h = np.array(items).T
    p,q = [boxes(events==pol,x,y) for pol in (1,-1)]
    same = np.where(s[:,None]>0,p,q)
    other = p+q-same
    inner = p+q
    ring = np.diff(inner,axis=1)
    compact = a/(w*h)
    features = np.column_stack([np.log1p(x) for x in (a,w,h,same,other,ring)])
    features = np.column_stack((np.ones(len(a)),s,compact,np.minimum(w,h)/np.maximum(w,h),
                                features,features*s[:,None],features**2/4))
    # Favor an isolated filled blob with another polarity nearby.
    score = compact*np.sqrt(a)*(1+np.sqrt(other[:,2]))/(1+inner[:,3]-a)
    return np.column_stack((x,y)),features,score


class Teacher:
    def __init__(self):
        self.moments = None
        self.n = 0

    def observe(self, xy, features, center):
        if not len(xy) or not np.isfinite(center).all():
            return
        distance = np.linalg.norm(xy-center,axis=1)
        pos, neg = features[distance<=4], features[distance>10]
        if not len(pos) or not len(neg):
            return
        if self.moments is None:
            d = features.shape[1]
            self.moments = np.zeros((2,d,d))
        for m, x in zip(self.moments,(pos,neg)):
            m += x.T@x/len(x)
        self.n += 1

    def read(self):
        if not self.n:
            return None
        p,q = self.moments/self.n
        weights = np.linalg.solve(p+q+.01*np.eye(len(p)),p[0]-q[0])
        return weights,p[0].copy()


def locate(packet, bank):
    xy, features, simple = packet
    def choose(scores):
        return xy[scores.argmax()].tolist()
    out = dict(simple=choose(simple) if len(xy) else None)
    for name, model in bank.items():
        enabled = model is not None and len(xy)
        out[name] = choose(features@model[0]) if enabled else None
        if name=='three':
            out['positive'] = choose(-np.linalg.norm(features-model[1],axis=1)) if enabled else None
    return out

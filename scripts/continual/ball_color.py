"""CL266. RGB only. The same silhouette interface for either ball color."""
import numpy as np
from scipy import ndimage
from scripts.experimental.tt1061_wrist_bounce import _sight as orange
from scripts.experimental.tt29_vision import Sighting


def neutral(rgb):
    r,g,b = rgb.transpose(2,0,1)
    spread = np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)
    labels,n = ndimage.label((r>=72)&(spread<=6),np.ones((3,3),bool))
    out,best = None,0.
    h,w = r.shape
    areas = np.bincount(labels.ravel(),minlength=n+1)
    for j,(y,x) in enumerate(ndimage.find_objects(labels,max_label=n),1):
        a = int(areas[j])
        if a<12 or y.start==0 or x.start==0 or x.stop==w or y.stop==h:
            continue
        size = max(y.stop-y.start,x.stop-x.start)
        # Same compactness criterion as the original orange detector.
        compact = a/(size*size)
        if size>min(h,w)//3 or compact<.48:
            continue
        mask = labels[y,x]==j
        if r[y,x][mask].max()<150:
            continue
        radius = np.sqrt(a/np.pi)
        score = min(radius,9.)+3.*compact
        if score>best:
            dy,dx = np.nonzero(mask)
            out = Sighting(np.array([x.start+dx.mean(),y.start+dy.mean()]),float(radius),False,a)
            best = score
    return out


def automatic(rgb):
    primary = orange(rgb)
    return neutral(rgb) if primary is None else primary

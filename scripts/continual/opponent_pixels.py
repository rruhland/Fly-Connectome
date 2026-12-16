"""CL323. Visual rival cues without opponent telemetry or event labels."""
import numpy as np


def mask(image):
    r,g,b = image[:160].astype(np.int16).transpose(2,0,1)
    y,x = np.where((r>=42)&(r<=76)&(g-r>=2)&(g-r<=5)&(b-r>=6)&(b-r<=12))
    return np.column_stack([x,y])


def moments(pts):
    if len(pts)<18:
        return None
    pts = np.asarray(pts,float)
    center = np.median(pts,axis=0)
    pts = pts[np.max(abs(pts-center),axis=1)<=9]
    if len(pts)<18:
        return None
    center = pts.mean(0)
    rel = pts-center
    return np.r_[center,len(pts), (rel.T@rel/len(pts))[np.triu_indices(2)]]


def read(frames):
    return [mask(frames[k]).tolist() for k in ('left','right')]


def features(observations):
    rows = []
    for pair in observations:
        a,b = map(moments,pair)
        if a is None or b is None:
            return None
        rows.append(np.r_[a,b])
    before,mid,last = rows
    return np.r_[(before+mid+last)/3,last-before]

"""Offline check of small face rotations under paddle translation and camera perspective."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_outline import match, normal, outlines, separation
from scripts.continual.bounce_rim import rim_face
from .desk_pixels import scene


def basis(n):
    u = np.cross(n,[0.,0.,1.])
    u /= np.linalg.norm(u)
    return np.stack((u,np.cross(n,u)))


def project(center,n,f):
    """Pinhole projection of the rim of a 152 mm disk."""
    a = np.arange(128)*np.pi/64
    xyz = center+.076*np.stack((np.cos(a),np.sin(a)),axis=1)@basis(n)
    return [320.,240.]+f*xyz[:,:2]/xyz[:,2:]


def frame(background,points,rng,occluded):
    image = background.copy()
    cv2.fillConvexPoly(image,np.rint(16*points).astype(np.int32),(24,28,173),cv2.LINE_AA,shift=4)
    center = np.mean(points,axis=0)
    r = np.ptp(points[:,0])/2
    if occluded:
        cv2.circle(image,tuple(np.rint(center+[.45*r,0]).astype(int)),round(.26*r),(21,133,240),-1)
    gain = rng.uniform(.45,1.12)
    image = cv2.convertScaleAbs(image,alpha=gain)
    return cv2.GaussianBlur(image,(5,5),1.15)


def pair(seed,angle,background=None,occluded=False):
    rng = np.random.default_rng(seed)
    f = rng.uniform(460.,810.)
    z = f*.076/rng.uniform(54.,93.)
    c = z*np.r_[rng.uniform([0.,80.],[130.,134.])/f,1.]
    move = rng.uniform([-.025,-.050,-.020],[.025,.01,.020])
    a,b,d = np.deg2rad(rng.uniform([-10.,3.,0.],[10.,18.,360.]))
    n = np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),-np.sin(b)])
    t = np.deg2rad(angle)
    next_n = np.cos(t)*n+np.sin(t)*(np.array([np.cos(d),np.sin(d)])@basis(n))
    if background is None:
        background = scene(rng)
    disks = project(c,n,f),project(c+move,next_n,f)
    frames = frame(background,disks[0],rng,False),frame(background,disks[1],rng,occluded)
    first,second = map(outlines,frames)
    base = tuple(map(rim_face,frames))
    if any(c is None for c,_ in base):
        base = None
    # Synthetic vertical feedback proxy, with uncertain scale and 4 mm noise.
    lift = -move[1]*rng.uniform(.8,1.2)+rng.normal(0.,.004)
    def estimate(pair,focal=600.):
        if pair is None:
            return None,False
        correct = all(np.linalg.norm(center-d.mean(axis=0))<=6. for (center,_),d in zip(pair,disks))
        return separation(*(normal(*p,focal) for p in pair)),correct
    return dict(parallel=estimate(base,None),approx=estimate(base),known=estimate(base,f),
                position=estimate(match(first,second)),feedback=estimate(match(first,second,lift)),
                reversed=estimate(match(first,second,-lift)),
                preferred=estimate(match(first,second,lift,preference=.10)),
                preferred_blind=estimate(match(first,second,preference=.10)))


def panel(first,count,angle,background=None,occluded=False):
    rows = [pair(i,angle,background,occluded) for i in range(first,first+count)]
    result = dict(first=first,count=count,angle=angle,occluded=occluded)
    for k in rows[0]:
        values = np.array([r[k][0] for r in rows if r[k][0] is not None])
        errors = np.abs(values-angle)
        result[k] = dict(seen=len(values),matched=sum(r[k][1] for r in rows),
                         within_one=int(np.sum(errors<1.)),
                         both=sum(bool(r[k][1] and r[k][0] is not None and abs(r[k][0]-angle)<1.)
                                  for r in rows),
                         error_p50_p90=np.percentile(errors,[50,90]).round(3).tolist() if len(values) else None)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,default=204300)
    cli.add_argument("--count",type=int,default=160)
    cli.add_argument("--held",type=Path)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected a positive count")
    cv2.setNumThreads(1)
    background = None
    report = {}
    if a.held:
        images = sorted(a.held.glob("*.npy"))
        estimates = []
        for i,path in enumerate(images):
            image = np.ascontiguousarray(np.load(path,allow_pickle=False)[0,:,:,::-1])
            if i==9:
                background = image
            estimates.append(normal(*rim_face(image)))
        near = [x for x in estimates[3:9] if x is not None]
        report.update(stills=len(images),seen=sum(x is not None for x in estimates),
                      group_seen=len(near),group_spread=max((separation(x,y) for x in near for y in near),
                                                             default=None))
    report["room"] = background is not None
    report["panels"] = [panel(a.first,a.count,angle,background,occluded)
                        for occluded in (False,True) for angle in (0,2,5)]
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

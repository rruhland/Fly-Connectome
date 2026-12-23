"""Measure blade center and half-span errors after overlapping red objects."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.continual.bounce_desk import red_face
from scripts.continual.bounce_rim import rim_face
from .desk_pixels import scene


def vector(result):
    xy, shape = result
    if xy is None:
        return None
    return np.r_[xy, np.sqrt(np.linalg.eigvalsh(shape)[-1])]


def render(seed, case, background=None):
    rng = np.random.default_rng(seed)
    image = scene(rng) if background is None else background.copy()
    x,y = rng.integers([260,304],[458,407])
    radius = rng.integers(52,108)
    tilt = rng.uniform(-24.,24.)
    ratio = rng.uniform(.2,.51)
    dx,dy = rng.uniform(-.67,.67),rng.uniform(.20,.72)
    color = tuple(map(int,rng.integers([14,16,142],[41,55,212])))
    clutter = int(x+dx*radius),int(y+dy*radius)
    def obstacle():
        if case in ("round","empty_round"):
            cv2.circle(image,clutter,int(.44*radius),color,-1)
        elif case in ("grip","empty_grip"):
            u,v = clutter
            cv2.rectangle(image,(u-23,v-18),(u+18,v+53),color,-1)
        elif case=="occlusion":
            cv2.circle(image,clutter,int(.38*radius),(84,106,138),-1)
    if case!="occlusion":
        obstacle()
    target = None
    if not case.startswith("empty"):
        cv2.ellipse(image,(x,y),(radius,round(ratio*radius)),tilt,0,360,(25,35,177),-1)
        target = np.array([x,y,radius])
    if case=="occlusion":
        obstacle()
    gain = rng.uniform(.28,1.2) * rng.uniform(.84,1.16,3)
    lut = np.clip(np.arange(256)[:,None]*gain,0,255).astype(np.uint8)
    frame = cv2.LUT(image,lut.reshape(256,1,3))
    return cv2.GaussianBlur(frame,(5,5),1.15),target


def measure(first,count,case,background=None):
    elapsed,errors = [],[]
    for i in range(first,first+count):
        image,target = render(i,case,background)
        values,costs = [],[]
        for f in (red_face,rim_face)[::1 if i%2 else -1]:
            start = time.perf_counter()
            result = f(image)
            costs.append(1000*(time.perf_counter()-start))
            v = vector(result)
            values.append(np.inf if v is None else (0 if target is None else np.linalg.norm(v-target)))
        elapsed.append(costs[::1 if i%2 else -1])
        errors.append(values[::1 if i%2 else -1])
    z = np.asarray(errors)
    good = z<=5
    return dict(seen=np.isfinite(z).sum(axis=0).tolist(),
                within5=None if target is None else good.sum(axis=0).tolist(),
                over10=None if target is None else ((z>10)&np.isfinite(z)).sum(axis=0).tolist(),
                gained=int((~good[:,0]&good[:,1]).sum()),lost=int((good[:,0]&~good[:,1]).sum()),
                ms_p50_p95=np.percentile(elapsed,[50,95],axis=0).round(3).tolist())


def summarize(panels):
    from .pitch_score import assisted
    from .label_audit import paired
    def success(row):
        return int(bool(row["settled"]) and len(assisted(row))>=2)
    result = {}
    for role in panels[0]["summary"]:
        data = [(p["transfer"],i,item[role]) for p in panels for c in p["cases"].values()
                for i,item in enumerate(c["rows"])]
        rows = [r for _,_,r in data]
        errors = [r["error_px"] for r in rows if r["error_px"] is not None]
        score = dict(n=len(rows),acquired=len(errors),within5=sum(x<=5 for x in errors),
                     over10=sum(x>10 for x in errors),
                     locked=sum(any(x[5] for x in r["trace"]) for r in rows),
                     early=sum(r["early"] for r in rows),trigger=sum(r["trigger"] for r in rows),
                     up=sum(bool(r["hits"]) and r["hits"][0]["speed"]>.01 for r in rows),
                     settled=sum(bool(r["settled"]) for r in rows),
                     repeats=sum(success(r) for r in rows),
                     first_two=sum(success(r) for _,i,r in data if i<2),
                     changed=sum(success(r) for transfer,_,r in data if transfer))
        if role!="prior":
            score["paired"] = paired(panels,role,"prior")
        result[role] = score
    if "frozen" in result:
        result["relative"]["vs_frozen"] = paired(panels,"relative","frozen")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,default=156000)
    cli.add_argument("--count",type=int,default=180)
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--panels",nargs="+",type=Path)
    a = cli.parse_args()
    if a.panels:
        print(json.dumps(summarize([json.loads(p.read_bytes()) for p in a.panels]),indent=2))
        return
    if a.count<1:
        cli.error("Expected a positive count")
    cv2.setNumThreads(1)
    for case in ("plain","round","grip","occlusion","empty_round","empty_grip"):
        print(case,json.dumps(measure(a.first,a.count,case)),flush=True)
    if a.folder:
        paths = sorted(a.folder.glob("*.npy"))
        if not paths:
            cli.error("Expected archived camera pairs")
        for i,path in enumerate(paths):
            image = np.ascontiguousarray(np.load(path,allow_pickle=False)[0,:,:,::-1])
            before,after = (vector(f(image)) for f in (red_face,rim_face))
            same = before is after or np.array_equal(before,after)
            print(i,"seen",before is not None,after is not None,"unchanged",same,flush=True)
            if i>=len(paths)-2:
                print(i,json.dumps(measure(a.first,a.count,"plain",image)),flush=True)


if __name__=="__main__":
    main()

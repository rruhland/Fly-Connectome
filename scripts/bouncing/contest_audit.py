"""Compare paddle selections with extra red objects. Offline, no camera access."""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_rim import rim_face
from .rim_audit import render, vector


def frame(seed,case,background):
    if case!="decoy":
        return render(seed,case,background)
    # An adversarial alternative. The nearer complete ellipse is a decoy
    # while an occluding object cuts into the face of interest.
    image,target = render(seed,"occlusion")
    cv2.ellipse(image,(137,169),(116,18),-7,0,360,(22,36,158),-1)
    return image,target


def measure(first,count,case,background=None):
    elapsed,errors = [],[]
    for i in range(first,first+count):
        image,target = frame(i,case,background)
        order = 1 if i%2 else -1
        err,cost = [],[]
        for f in (rim_face,contest_face)[::order]:
            start = time.perf_counter()
            result = f(image)
            cost.append(1.e3*(time.perf_counter()-start))
            v = vector(result)
            err.append(np.inf if v is None else (0. if target is None else np.linalg.norm(v-target)))
        elapsed.append(cost[::order])
        errors.append(err[::order])
    z = np.asarray(errors)
    good = z<=5.
    result = dict(case=case,first=first,n=count)
    for i,key in enumerate(("prior","contest")):
        median,p95 = np.percentile(np.asarray(elapsed)[:,i],[50,95])
        result[key+"_seen"] = np.isfinite(z[:,i]).sum()
        result[key+"_within5"] = good[:,i].sum() if target is not None else None
        result[key+"_over10"] = ((z[:,i]>10)&np.isfinite(z[:,i])).sum() if target is not None else None
        result[key+"_ms"] = round(float(median),4)
        result[key+"_p95"] = round(float(p95),4)
    return dict(result,gained=(~good[:,0]&good[:,1]).sum(),lost=(good[:,0]&~good[:,1]).sum())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,default=216000)
    cli.add_argument("--count",type=int,default=200)
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected a positive sample count")
    cv2.setNumThreads(1)
    rows = []
    for case in ("plain","round","grip","occlusion","empty_round","empty_grip","decoy"):
        rows.append(measure(a.first,a.count,case))
    if a.folder:
        sources = sorted(a.folder.glob("*.npy"))
        if not sources:
            cli.error("Expected saved camera pairs")
        for i,path in enumerate(sources):
            bg = np.ascontiguousarray(np.load(path,allow_pickle=False)[0,:,:,::-1])
            before,after = [vector(f(bg)) for f in (rim_face,contest_face)]
            print(i,before is not None,after is not None,np.array_equal(before,after),flush=True)
            row = measure(a.first,a.count,"plain",bg)
            rows.append(dict(row,case=f"room_{i}"))
    with a.out.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

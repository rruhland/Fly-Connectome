"""Test camera alignment with simultaneous exposure, angle and foreground changes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.continual.bounce_scene import Scene
from scripts.continual.bounce_perspective import Perspective,Relight
from .scene_score import background


def turn(angle,shift,scale,focal=None):
    transform = cv2.getRotationMatrix2D((320.,240.),angle,scale)
    transform[:,2] += shift
    if focal is None:
        return np.vstack((transform,[0.,0.,1.]))
    # Pinhole rotation with the principal point at the image center.
    yaw,pitch = np.arctan(np.asarray(shift)/focal)
    cy,sy,cp,sp = np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch)
    k = np.array([[focal,0.,320.],[0.,focal,240.],[0.,0.,1.]])
    rx = np.array([[1.,0.,0.],[0.,cp,sp],[0.,-sp,cp]])
    ry = np.array([[cy,0.,sy],[0.,1.,0.],[-sy,0.,cy]])
    transform[:,2] -= shift
    return np.vstack((transform,[0.,0.,1.]))@k@rx@ry@np.linalg.inv(k)


def project(transform,points):
    moved = transform@points
    if len(transform)==3:
        moved = moved[:2]/moved[2]
    return moved


def change(image,angle,shift,scale,gain,gamma,bias,focal=None):
    transform = turn(angle,shift,scale,focal)
    lut = np.clip(255.*gain*(np.arange(256)/255.)**gamma+bias,0,255).astype(np.uint8)
    frame = cv2.warpPerspective(cv2.LUT(image,lut),transform,(640,480),borderMode=cv2.BORDER_REPLICATE)
    return frame,transform


def evaluate(frame,seed,count,models):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        kind = ("light","both","turn","still","monitor","occlusion","tilt","dusk")[i%8]
        src = frame.copy() if frame is not None else background(seed+i)
        ref = src.copy()
        cv2.circle(ref,(405,126),21,(21,132,233),-1)
        cv2.circle(src,(418,246),24,(21,124,237),-1)
        if kind=="monitor":
            src[45:216,367:620] = rng.integers(0,256,(171,253,3),dtype=np.uint8)
        if kind=="occlusion":
            src.fill(0)
        move = kind in ("turn","both","monitor","tilt","dusk")
        angle = rng.uniform(-7.,7.) if move else 0.
        shift = rng.uniform([-70,-34],[70,34]) if move else np.zeros(2)
        scale = rng.uniform(.92,1.08) if move else 1.
        light = kind in ("light","both","monitor","dusk")
        gain = rng.choice([.45,.6,1.42,1.75]) if light else 1.
        bias = rng.uniform(-12.,22.) if light else 0.
        gamma = rng.uniform(.76,1.37) if light else 1.
        focal = rng.uniform(360.,780.) if kind in ("tilt","dusk") else None
        image,transform = change(src,angle,shift,scale,gain,gamma,bias,focal)
        noise = rng.normal(0,3,image.shape[:2]).astype(np.int16)
        image = cv2.add(image,cv2.merge([noise]*3),dtype=cv2.CV_8U)
        points = np.array([[315,440,513,390],[350,160,360,242],[1,1,1,1.]])
        raw = np.vstack((project(transform,points),points[2]))
        record = dict(kind=kind)
        for name,cls in models.items():
            tracker = cls()
            tracker.locate(ref)
            start = perf_counter()
            matrix = tracker.locate(image)
            elapsed = (perf_counter()-start)*1000
            error = None if matrix is None else float(
                np.linalg.norm(project(matrix,raw)-points[:2],axis=0).max())
            record[name] = (error,elapsed)
        rows.append(record)
    return rows


def stats(rows):
    summary = {}
    for kind in dict.fromkeys(row["kind"] for row in rows):
        result = summary[kind] = {}
        for role in rows[0].keys()-{"kind"}:
            sample = [r[role] for r in rows if r["kind"]==kind]
            errors = [e for e,_ in sample if e is not None]
            result[role] = dict(n=len(sample),missing=len(sample)-len(errors),
                                over3=sum(e>3. for e in errors),over10=sum(e>10. for e in errors),
                                p95_px=round(float(np.percentile(errors,95)),2) if errors else None,
                                p95_ms=round(float(np.percentile([ms for _,ms in sample],95)),2))
    return summary


def flights(panels):
    """Pool matched drops. Count reference changes separately from command stops."""
    from .headroom_audit import report
    scores = report(panels)
    for k,item in scores.items():
        rows = [row[k] for d in panels for case in d["cases"].values() for row in case["rows"]]
        error = [e for r in rows for e in r["alignment"]]
        stops = [r for r in rows if r["controller"]=="Camera reference changed"]
        item.update(acquired=sum(r["acquired"] for r in rows),
                    changed=sum(bool(r["changed"]) for r in rows),ended=len(stops),
                    ended_active=sum(r["trigger"] for r in stops),
                    missing=sum(r["missing"] for r in rows),frames=len(error),
                    p95_px=round(float(np.percentile(error,95)),2) if error else None)
    return scores


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,default=137000)
    cli.add_argument("--count",type=int,default=60)
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--runs",type=Path,nargs="+")
    a = cli.parse_args()
    cv2.setNumThreads(1)
    if a.runs:
        print(json.dumps(flights([json.loads(p.read_text()) for p in a.runs]),indent=2))
        raise SystemExit
    if not a.out:
        cli.error("Provide --out for image trials or --runs for completed simulations")
    images = [None]
    if a.folder:
        images = [np.ascontiguousarray(np.load(path,allow_pickle=False)[0,:,:,::-1])
                  for path in sorted(a.folder.glob("*.npy"))]
        images = [im for im in images if im.mean()>30.]
    if not images or a.count<1:
        cli.error("Expected a usable background and positive count")
    models = dict(prior=Scene,local=Perspective,matched=Relight,full=lambda:Perspective("full"))
    rows = [r for j,image in enumerate(images)
            for r in evaluate(image,a.first+1000*j,a.count,models)]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=stats(rows),rows=rows),allow_nan=False)+"\n")
    print(json.dumps(stats(rows)))

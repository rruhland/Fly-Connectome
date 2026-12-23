"""Desk 05. Test release on translated and rotated desk images."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.continual.bounce_desk import Vertical, blade_reference, red_face
from scripts.continual.bounce_scene import Scene
from .desk_pixels import scene, sequence
from .ready_views import LightTrack


def background(seed):
    rng = np.random.default_rng(seed)
    image = scene(rng)
    # A few stationary, textured regions in addition to the changing screen.
    for _ in range(80):
        x,y = rng.integers([0,0],[315,275])
        shade = int(rng.uniform(35,225))
        cv2.rectangle(image,(x,y),(x+int(rng.integers(4,25)),y+int(rng.integers(5,21))),
                      (shade,shade,shade),-1)
    return image


def trial(seed,case,move,held,*,wall=None):
    image = background(seed)
    if wall is not None:
        # Test texture of the actual scene without keeping room images.
        image[:275] = wall[:275]
    stream = sequence(seed,case,background=image,negative=held)
    scene_tracker = Scene()
    ball_tracker = LightTrack()
    refs = {"fixed":[],"aligned":[]}
    states = {}
    output = dict(errors=[],timing=[],lost=0,resets=0,fixed=None,aligned=None)
    for i,(t,frame,truth,impact) in enumerate(stream):
        if t>=impact:
            break
        # Camera moves before or during release, with a stable wrist sighting.
        shift = np.clip((i-5)/4,0,1) if move=="sweep" else int(i>=7)
        dx,dy,angle = {"still":(0,0,0),"nod":(0,20,0),"turn":(51,-15,4),
                       "sweep":(-72,34,-5)}[move]
        transform = cv2.getRotationMatrix2D((320,240),angle*shift,1.)
        transform[:,2] += np.array([dx,dy])*shift
        frame = cv2.warpAffine(frame,transform,(640,480),borderMode=cv2.BORDER_REPLICATE)
        ball = ball_tracker.locate(t+1,frame)
        blade,shape = red_face(frame)
        start = time.perf_counter()
        marks = scene_tracker.observe(frame,ball,blade,shape)
        output["timing"].append(1000*(time.perf_counter()-start))
        if i>0 and marks["scene"]!=prior:
            states.pop("aligned",None)
            refs["aligned"].clear()
            output["resets"] += 1
        prior = marks["scene"]
        if marks["transform"] is None:
            output["lost"] += 1
        elif truth is not None and shift>0:
            # Ground truth only scores registration. No known shift enters either tracker.
            raw = transform@np.r_[truth[:2],1.]
            undo = marks["transform"]@np.r_[raw,1.]
            output["errors"].append(float(np.linalg.norm(undo-truth[:2])))
        for name,row in (("fixed",dict(ball=ball,blade=blade,shape=shape)),("aligned",marks)):
            if name not in states:
                refs[name].append(row)
                try:
                    states[name] = Vertical(blade_reference(refs[name]))
                except ValueError:
                    pass
                continue
            track = states[name]
            track.observe(t+1,row["ball"],(321,108,22),row["blade"])
            if track.released and output[name] is None:
                output[name] = round(1000*t,2)
    return output


def study(start,count,*,wall=None):
    results = {}
    for move in ("still","nod","turn","sweep"):
        rows = [(held,trial(seed,case,move,held,wall=wall))
                for case in ("fast","auto","dim","change") for seed in range(start,start+count)
                for held in (True,False)]
        errors = [v for _,r in rows for v in r["errors"]]
        elapsed = [v for _,r in rows for v in r["timing"]]
        item = dict(per_group=len(rows)//2,lost_frames=sum(r["lost"] for _,r in rows),
                    resets=sum(r["resets"] for _,r in rows),
                    p95_ms=round(float(np.percentile(elapsed,95)),2),
                    p95_px=round(float(np.percentile(errors,95)),2) if errors else None)
        for k in ("fixed","aligned"):
            item[k] = dict(held=sum(h and r[k] is not None for h,r in rows),
                           early=sum(not h and r[k] is not None and r[k]<0 for h,r in rows),
                           released=sum(not h and r[k] is not None and r[k]>=0 for h,r in rows))
        print(move,item,flush=True)
        results[move] = item
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=94800)
    parser.add_argument("--count",type=int,default=6)
    parser.add_argument("--out",type=Path,default=Path("runs/desk/scene.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = study(args.start,args.count)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")

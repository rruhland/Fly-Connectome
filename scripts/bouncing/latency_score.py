"""Desk 09. Replay held RGB pairs, stress release pixels and vary processing budgets.

No transport, sockets or device access. Only aggregate scores and simulated
movements are written. Hold camera delivery time separate from exposure lag.
"""
import argparse
from base64 import b64decode
from functools import partial
import json
from pathlib import Path
import time

import cv2
import numpy as np

from . import desk_pixels
from .cameras import Track, monitor, preview
from .equilibrium_score import panel
from .plate_score import Camera
from .ready_views import LightTrack, Scene, red_face


def percentiles(times):
    return np.percentile(times,[50,95]).round(2).tolist() if times else None


def archived(pairs,repeats=5):
    """Measure capture-return to mark, excluding sensor, rotation, threading and paint."""
    if not pairs:
        raise ValueError("Expected held RGB pairs")
    paths = ("monitor","native")
    views = ("table","arm")
    times = {k:{view:[] for view in views} for k in paths}
    marks = {k:[] for k in paths}
    for j in range(repeats+1):
        for pair in pairs:
            for i,view in enumerate(views):
                raw = np.ascontiguousarray(pair[i,:,:,::-1])
                fast = raw[::12,::12].mean()<24
                for k in paths[::1 if j%2 else -1]:
                    track,light = Track(),LightTrack()
                    scene = Scene() if i==0 else None
                    previous = None
                    for n in range(3):
                        stamp = 1+n/30
                        start = time.perf_counter()
                        if k=="native":
                            image,_ = preview(raw,fast)
                        else:
                            frame = monitor(raw,fast,stamp,30,"auto",track,previous)
                            previous = frame["ball"]
                            image = cv2.imdecode(np.frombuffer(b64decode(frame["jpeg"]),np.uint8),1)
                        ball = light.locate(stamp,image)
                        blade = None
                        if scene is not None:
                            blade,shape = red_face(image)
                            scene.observe(image,ball,blade,shape)
                        elapsed = 1000*(time.perf_counter()-start)
                        if j:
                            times[k][view].append(elapsed)
                    if j==0:
                        marks[k].append((ball,blade))
    summary = {k:dict(ms={v:percentiles(ts) for v,ts in times[k].items()},
                      balls=sum(b is not None for b,_ in marks[k]),
                      blades=sum(f is not None for _,f in marks[k])) for k in paths}
    for i,name in enumerate(("ball","blade")):
        errors = [np.linalg.norm(np.subtract(a[i][:2],b[i][:2]))
                  for a,b in zip(*marks.values()) if a[i] is not None and b[i] is not None]
        summary[name] = dict(shared=len(errors),max_px=round(float(max(errors)),2) if errors else None)
    return dict(pairs=len(pairs),per_view=len(pairs)*3*repeats,summary=summary)


def pixels(first,count):
    cv2.setNumThreads(1)
    return {k:desk_pixels.panel(first,count,factories=dict(light=LightTrack),compress=k=="monitor")
            for k in ("monitor","native")}


# Per-view median processing budgets in ms, rounded from the held-pair replay.
BUDGETS = {"prior":(28,17),"native":(9,1)}
TAIL = {"prior":(34,21),"native":(14,2)}
ROLES = dict(prior="pan",relative="pan",hold="hold",reset="reset",fresh="pan",
             frozen="pan_frozen",cold="pan_cold")


class Delivered(Camera):
    def __init__(self,body,rng,*,budget):
        super().__init__(body,rng)
        self.cost = dict(zip(("table","arm"),budget))

    def feed(self,t):
        return {k:[r for r in rows if r["stamp"]+self.cost[k]/1000<=t]
                for k,rows in self.rows.items()}


def drops(first,count,*,transfer=False,initial=None,roles=ROLES,budgets=BUDGETS):
    cameras = {k:partial(Delivered,budget=budgets["prior" if k=="prior" else "native"])
               for k in roles}
    result = panel(first,count,transfer=transfer,initial=initial,roles=roles,
                   trim_only=True,camera_factories=cameras)
    result["budgets_ms"] = budgets
    rows = [r for case in result["cases"].values() for r in case["rows"]]
    for k in roles:
        motions = [row[k] for row in rows if row[k]["first_ms"] is not None]
        lead = [r["hits"][0]["ms"]-r["first_ms"] for r in motions if r["hits"]]
        result["summary"][k].update(first_ms=percentiles([r["first_ms"] for r in motions]),
                                     before_hit=sum(x>0 for x in lead),lead_ms=percentiles(lead))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test",choices=("drops","pixels","held"))
    parser.add_argument("--pairs",type=Path,default=Path("runs/visibility/held"))
    parser.add_argument("--first",type=int,default=97200)
    parser.add_argument("--count",type=int,default=4)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--tail",action="store_true",help="Stress both online paths at fixed p95 cost")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)  # Match console.main.
    if args.count<=0:
        parser.error("count must be positive")
    if args.test=="held":
        data = archived([np.load(p,allow_pickle=False) for p in sorted(args.pairs.glob("*.npy"))])
        print(data)
    elif args.test=="pixels":
        data = pixels(args.first,args.count)
    else:
        if args.tail:
            data = drops(args.first,args.count,transfer=args.transfer,
                         roles=dict(prior="pan",relative="pan"),budgets=TAIL)
        else:
            data = drops(args.first,args.count,transfer=args.transfer)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()

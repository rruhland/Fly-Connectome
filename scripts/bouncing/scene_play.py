"""Closed-loop desk camera turns. No hardware, external data or saved images."""
import argparse
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_scene import Scene, normalize
from .plate_score import BODIES, CL694, HOME, Camera, build, run, summarize
from .scene_score import background


def transforms(seed):
    """Estimate alignment only from background pixels, before scoring trajectories."""
    reference = background(seed)
    tracker = Scene()
    frames = []
    sign = 1 if seed%2 else -1
    for i in range(7):
        strength = i/6.
        camera = cv2.getRotationMatrix2D((320,240),sign*strength*5,1.)
        camera[:,2] += [sign*strength*99,strength*16]
        image = cv2.warpAffine(reference,camera,(640,480),borderMode=cv2.BORDER_REPLICATE)
        correction = tracker.locate(image)
        if tracker.generation!=1:
            raise RuntimeError("Reference changed during sweep")
        frames.append((camera,correction))
    return frames


class Turn(Camera):
    def __init__(self,body,rng,*,frames,mode):
        super().__init__(body,rng)
        self.frames,self.mode = frames,mode

    def capture(self,t,w):
        new = self.times[0]<=t
        super().capture(t,w)
        if not new or self.mode=="stationary":
            return
        # Shift the table view just after nominal first impact. The wrist
        # remains attached to the body, with independent noise and timing.
        step = max(0,min(6,int((t-.716)*60)))
        transform,correction = self.frames[step]
        row = self.rows["table"][-1]
        for key in ("blade","ball"):
            mark = row[key]
            if mark is None:
                continue
            u,v = transform@np.r_[mark[:2],1.]
            r = mark[2] if key=="ball" else 0.
            row[key] = ([u,v,r] if key=="ball" else [u,v]) if r<u<640-r and r<v<480-r else None
        if self.mode=="aligned":
            ball,blade,_ = ((None,None,None) if correction is None else
                            normalize(correction,row["ball"],row["blade"],None))
            row["registered"] = dict(scene=1,transform=correction,ball=ball,blade=blade)


def study(start,count):
    modes = ("stationary","fixed","aligned")
    roles = ("hold","reset","pan","pan_frozen","pan_cold","carry")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    memory = dict.fromkeys(modes)
    blocks = {}
    for i,(name,body) in enumerate(BODIES.items()):
        rows = []
        for seed in range(start+i*count,start+(i+1)*count):
            frames = transforms(seed)
            row = {}
            for mode in modes:
                camera = partial(Turn,frames=frames,mode=mode)
                for role in roles:
                    entry,t = run(model,arm,seed,body,"pan" if role=="carry" else role,
                                  memory=memory[mode] if role=="carry" else None,camera_factory=camera)
                    if role=="carry":
                        memory[mode] = t.drop.learner.export()
                    entry["seen_after"] = sum(s["stamp"]>.85 and s["point"] is not None for s in t.samples)
                    row[mode+"_"+role] = entry
            rows.append(row)
        blocks[name] = rows
        print(name,flush=True)
    rows = sum(blocks.values(),[])
    report = summarize(rows)
    for k,item in report.items():
        item["seen_after"] = sum(r[k]["seen_after"] for r in rows)
        item["expired"] = sum(r[k]["controller"]=="Optical stream expired" for r in rows)
        print(k,*(item[name] for name in ("seen_after","expired","live_second","repeat","band")))
    return dict(start=start,count=count,summary=report,cases=blocks)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=95100)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--out",type=Path,default=Path("runs/desk/turn.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = study(args.start,args.count)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

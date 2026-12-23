"""Compare idle scheduling with identical camera timestamps on the fake bus."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_slot import slot
from .cadence_score import Comparison as Current, experiment

STUDIES = ("pilot","check","controls","room","fixed")


class Comparison(Current):
    def __init__(self,clocks,transfer,mode,*,scenes=None):
        super().__init__(clocks,transfer,"timing")
        self.group = mode[:-2]
        self.roles = dict(prior="pan",relative="pan")
        if self.group=="pilot":
            self.roles.update(regular="pan",phase="pan",spread="pan")
        elif self.group=="controls":
            self.roles.update(frozen="pan_frozen",broken="pan",cold="pan_cold",
                              fresh="pan",reset="reset",hold="hold")
        elif self.group=="check":
            self.roles.update(phase="pan")
        elif self.group not in ("room","fixed"):
            raise ValueError("Unknown schedule experiment")
        hz = int(mode[-2:])
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))

        if (self.group=="fixed" and not scenes) or (self.group!="fixed" and scenes is not None):
            raise ValueError("Only the fixed study needs a release panel")
        self.expected = {}
        self.source = {k:iter(scenes) for k in self.roles} if scenes else {}

    def placement(self,camera,k):
        if self.source:
            # Override the simulated person's guide height after placement,
            # before rendering the first frame. Never expose it to the tracker.
            capture = camera.capture
            scene = self.expected[k] = next(self.source[k])

            def fixed(t,world):
                if t==0.:
                    world.ball[2] = scene[2]
                capture(t,world)
            camera.capture = fixed
        super().placement(camera,k)

    def history(self,memory,weights):
        if self.group!="controls":
            super().history(memory,weights)

    def waiting(self,t,k):
        super().waiting(t,k)
        if k!="prior":
            method = k if k in ("regular","phase","spread") else "adaptive"
            if method=="adaptive" and self.group!="pilot":
                method = "paced"
            t.idle_interval = lambda now:slot(now,t.frames.processing,method=method) or 1/30

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if self.source and self.scenes[k]!=self.expected[k]:
            raise ValueError("Unmatched replay scene")
        if t.active is not None:
            done = [end for stamp,end,_ in t.frames.processing if end<=t.active and stamp<=t.active]
            if done:
                r["wait_ms"] = round(1000*(t.active-done[-1]),2)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=[s+str(hz) for s in STUDIES for hz in (20,30)],required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=8)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--releases",type=Path)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    scenes = None
    if a.releases:
        p = json.loads(a.releases.read_bytes())
        if (p["first"],p["count"],p["transfer"],p["study"][-2:])!=(a.first,a.count,a.transfer,a.study[-2:]):
            cli.error("Release panel must use the same seeds, transfer and camera timing")
        scenes = [row["prior"]["scene"] for c in p["cases"].values() for row in c["rows"]]
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,
                        comparison=partial(Comparison,scenes=scenes))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

"""Test the opening wrist increment with delayed fake drives and archived clocks."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_advance import Advance
from .cadence_score import Comparison as Timing, experiment
from .resume_score import drives

STUDIES = ("pilot","memory","controls","mixed","changed","fitted","predict","general")


class Comparison(Timing):
    def __init__(self,clocks,transfer,mode,*,ticks=None):
        self.ticks = ticks
        self.following = {}
        super().__init__(clocks,transfer,"timing")
        self.variant = mode[:-2]
        hz = int(mode[-2:])
        if self.variant not in STUDIES or hz not in (20,30):
            raise ValueError("Expected an opening study and camera rate")
        self.roles = dict(prior="pan",relative="pan")
        if self.variant=="pilot":
            self.roles.update(upward="pan",keep="pan",all="pan")
        elif self.variant=="memory":
            self.roles.update(local="pan",rotated="pan",fixed="pan",brake="pan",maximum="pan")
        elif self.variant in ("fitted","changed"):
            if not ticks:
                raise ValueError("Expected a fitted wrist increment")
            self.roles.update(maximum="pan",adaptive="pan",frozen="pan_frozen")
        elif self.variant in ("predict","general"):
            if not ticks:
                raise ValueError("Expected a fitted wrist increment")
            self.roles.update(upward="pan",blind="pan",frozen="pan_frozen",cold="pan_cold")
        elif self.variant=="mixed":
            self.roles.update(adaptive="pan",frozen="pan_frozen")
        else:
            self.roles.update(frozen="pan_frozen",broken="pan",cold="pan_cold",
                              fresh="pan",reset="reset",hold="hold")
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))

    def history(self,memory,weights):
        if self.variant in ("pilot","memory"):
            super().history(memory,weights)

    def configure(self,t,k):
        super().configure(t,k)
        if k!="prior" and t.pitch_projection is not None:
            mode = k if self.variant in ("pilot","memory") or k=="adaptive" else "maximum"
            ticks = self.ticks if k in ("relative","frozen") else None
            if self.variant in ("predict","general"):
                mode = k if k in ("upward","blind") else "predict"
                ticks = self.ticks
            t.pitch_projection = Advance(t.pitch_projection,t.window,mode,ticks=ticks,
                                         previous=self.following.get(k))

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        projection = t.pitch_projection
        r.update(extra=None,paid=None)
        if isinstance(projection,Advance) and projection.mode=="predict":
            r.update(previous=projection.previous,following=projection.following)
            if projection.following is not None:
                self.following[k] = projection.following
        if isinstance(projection,Advance) and projection.extra is not None:
            r["extra"] = np.degrees(projection.extra).round(5).tolist()
            if projection.paid is not None:
                r["paid"] = np.degrees(projection.paid).round(5).tolist()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=[s+hz for s in STUDIES for hz in ("20","30")],required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=6)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    ticks = None
    if a.study.startswith(("fitted","changed","predict","general")):
        from .advance_fit import models, opening_ticks
        ticks = opening_ticks(models(a.folder/"drops"))
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,
                        comparison=partial(Comparison,ticks=ticks),
                        profiles=(drives(a.transfer,a.study.startswith(("changed","general")))
                                  if a.study.startswith(("mixed","changed","general")) else None))
    if ticks is not None:
        result["ticks"] = ticks
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

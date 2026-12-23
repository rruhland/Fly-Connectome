"""Compare matched moving grips and real releases in the fake desk session."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_grip import Grip
from .cadence_score import Comparison as Timing, experiment
from .carried_score import Comparison as Carried, drives, hands


class Comparison(Carried):
    def __init__(self,clocks,transfer,mode,*,patches):
        super().__init__(clocks,transfer,mode,patches=patches,ticks=None)
        self.recheck = "review" in mode
        self.release = mode.startswith("fall")
        self.roles = dict.fromkeys(("prior","relative","original"),"pan")
        if self.recheck:
            self.roles = dict.fromkeys(("prior","relative","instant"),"pan")
        hz = int(mode[-2:])
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))

    def waiting(self,t,k):
        super().waiting(t,k)
        if k!="prior":
            f = t.frames
            f.carry = f.track = Grip(f.track.blade,timing=f.wrist_times,
                                     contrast=5. if k=="original" else 1.75,
                                     review=self.recheck and k=="relative")

    def configure(self,t,k):
        Timing.configure(self,t,k)

    def outcome(self,t,k,r):
        Timing.outcome(self,t,k,r)
        if self.release:
            r["case"] = ("still","withdraw","follow")[self.seeds[k]%3]
        else:
            r.update(self.paths[k].metrics())
        r["vetoes"] = getattr(t.frames.track,"vetoes",[])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=[prefix+source+hz for prefix in ("","fall_")
                                        for source in ("held","drawn","review_held","review_drawn") for hz in ("20","30")],required=True)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=9)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--hands",type=Path,default=Path("runs/visibility/held"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    patches = hands(a.hands) if "held" in a.study else []
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,
                        comparison=partial(Comparison,patches=patches),
                        profiles=drives())
    result.update(patches=len(patches))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

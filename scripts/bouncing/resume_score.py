"""Replay a Ready restart before each draw, separating pitch memory from release cues."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_resume import Refresh
from .cadence_score import Comparison as Timing, experiment
from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER

STUDIES = ("pilot","check","controls","learn","transfer","switch","switch_check")


def drives(transfer,check):
    if check:
        if transfer:
            return {k:TRANSFER[k] for k in ("fast_dark","wrist","backlash","dim_load")}
        return dict(uneven=PROFILES["uneven"],partial=LOADS["partial"],
                    room=PROFILES["room"],stalled=PROFILES["stalled"])
    if transfer:
        return dict(fast_skew=TRANSFER["fast_skew"],weak=CHANGED["weak"],
                    shoulder=TRANSFER["shoulder"],lift=CHANGED["lift"])
    return dict(bright=PROFILES["bright"],wrist=LOADS["wrist"],
                quick_dim=PROFILES["quick_dim"],joint=LOADS["joint"])


class Comparison(Timing):
    def __init__(self,clocks,transfer,mode):
        super().__init__(clocks,transfer,"timing")
        self.study_name = mode[:-2]
        hz = int(mode[-2:])
        if self.study_name not in STUDIES or hz not in (20,30):
            raise ValueError("Expected a restart study and recorded camera rate")
        self.roles = dict(prior="pan",relative="pan",resume="pan")
        if self.study_name.startswith("switch"):
            self.roles = dict(prior="pan",relative="pan",warm="pan",weaker="pan")
        elif self.study_name in ("learn","transfer","controls"):
            self.roles.update(online="pan",warm="pan")
        if self.study_name=="controls":
            self.roles.update(frozen="pan_frozen",broken="pan",cold="pan_cold",
                              fresh="pan",reset="reset",hold="hold")
        elif self.study_name in ("pilot","check"):
            self.roles.update(motor="pan",optical="pan")
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))

    def history(self,memory,weights):
        # Only normal Ready donates experience in the factorial comparison.
        if self.study_name.startswith("switch"):
            weights["relative"] = 0.
            self.previous.pop("relative",None)
            return
        if self.study_name!="controls":
            super().history(memory,weights)
        self.edge = weights["prior"]==0.
        for k in self.roles:
            if k!="prior":
                self.previous.pop(k,None)
            if k in ("relative","optical","online"):
                weights[k] = 0.

    def configure(self,t,k):
        super().configure(t,k)
        if k=="motor":
            t.frames.track.enabled = True
        elif k=="optical":
            t.frames.track.enabled = self.edge
        refresh = k in ("online","warm","weaker","frozen","broken","cold","fresh")
        if refresh and t.pitch_projection is not None:
            t.pitch_projection = Refresh(t.pitch_projection,lambda:(t.session.log,t.active),
                                         weaker_only=k=="weaker")
        t.edge_enabled = t.frames.track.enabled

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if isinstance(t.pitch_projection,Refresh):
            r["learned"] = t.pitch_projection.weight
        r["edge_enabled"] = getattr(t,"edge_enabled",None)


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
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,comparison=Comparison,
                        profiles=drives(a.transfer,a.study.startswith(("check","transfer","switch_check"))))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

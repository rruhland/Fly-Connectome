"""Test hand-motion vetoes on matched rendered drops and a simulated bus."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_coupling import Coupling
from .aim_score import Comparison as Projected
from .cadence_score import Comparison as Timing, experiment

STUDIES = ("pilot","controls","controls_roll","check","angled")


class Comparison(Projected):
    def __init__(self,clocks,transfer,mode):
        self.study_name = mode[:-2]
        rolled = self.study_name in ("pilot","controls_roll","angled")
        super().__init__(clocks,transfer,("controls_guard" if rolled else "controls")+mode[-2:])
        self.roles = dict(prior="pan",relative="pan")
        if self.study_name=="pilot":
            self.roles.update(extended="pan",strict="pan",confirm="pan")
        elif self.study_name in ("check","angled"):
            self.roles.update(contour="pan")
        elif self.study_name in ("controls","controls_roll"):
            self.roles.update(frozen="pan_frozen",broken="pan",cold="pan_cold",
                              fresh="pan",reset="reset",hold="hold")
        else:
            raise ValueError("Unknown hand study")
        hz = int(mode[-2:])
        self.regime = dict.fromkeys(self.roles,(hz,hz,0))

    def guidance(self,k):
        return True,True

    def history(self,memory,weights):
        if not self.study_name.startswith("controls"):
            Timing.history(self,memory,weights)

    def prepare(self,cam,k):
        super().prepare(cam,k)
        self.rigs[k].wrist_color = True

    def waiting(self,t,k):
        super().waiting(t,k)
        f = t.frames
        method = k if k in ("extended","strict","confirm","contour") else "relative"
        if self.study_name=="controls":
            method = "contour"
        f.carry = f.track = (Boundary(f.track.blade,f.wrist_times,"guarded") if k=="prior"
                             else Coupling(f.track.blade,f.wrist_times,method))

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        # The original trace callback belongs to the replaced detector.
        r.pop("trace",None)
        r["challenges"] = getattr(t.frames.track,"challenges",[])
        if r["xyz"]!=self.release["prior"]["xyz"]:
            raise ValueError("A release check changed initial placement")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=[s+str(hz) for s in STUDIES for hz in (20,30)],required=True)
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
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study,comparison=Comparison)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

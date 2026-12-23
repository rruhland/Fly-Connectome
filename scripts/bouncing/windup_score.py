"""Desk 27. Pitch saturation after real command shaping on a fake bus."""
import numpy as np

from scripts.continual.bounce_pitch import PITCH
from scripts.continual.bounce_windup import unwind
from .capacity_score import Comparison as Drives
from .label_score import run_cli


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="pilot":
            self.roles.update(lift="pan",down="pan",half="pan",issued="pan",shift="pan",loaded="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold",fresh="pan")

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is None:
            return
        mode = k if k=="prior" or (self.study=="pilot" and k!="relative") else "limit"
        ack = t.acknowledge
        t.windup = []
        p = t.drop.player
        bus = t.drop.policy.motor.__self__
        def confirm(issued):
            if t.active is not None:
                gap = np.degrees((p.ref-bus.sent)[PITCH])
                t.windup.append([round(1000*(t.session.last-t.active)),*gap.round(3).tolist()])
                ref = t.window.expected if t.window.expected is not None else t.home
                unwind(p,bus,ref,issued,mode)
            ack(issued)
        t.acknowledge = confirm

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if k=="prior":
            r["gap"] = t.windup


if __name__=="__main__":
    run_cli(__doc__,("pilot","pair","check"),Comparison)

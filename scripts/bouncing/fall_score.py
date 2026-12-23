"""Compare release evidence and paddle identification after a change of view."""
import numpy as np

from scripts.continual.bounce_crescent import Fall
from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_rim import rim_face
from .arc_score import Comparison as Aligned
from .label_score import run_cli
from .rejoin_score import Comparison as Panel
from .trace_score import Comparison as Trace

PANELS = ("trace","search","contest","rank","rank_controls")


class Comparison(Panel):
    def __init__(self,study):
        super().__init__("pilot_grip" if study.endswith("_grip") else "pilot")
        self.test = study.removesuffix("_grip")
        self.contest = self.test in ("contest","rank","rank_controls")
        if self.test=="trace":
            self.roles = dict(relative="pan")
        elif self.test=="search":
            self.roles = dict(prior="pan",relative="pan",wide="pan",free="pan",strict="pan")
        else:
            self.roles = dict(prior="pan",relative="pan")
            if self.test!="contest":
                self.roles.update(late="pan",frozen="pan_frozen")
            if self.test=="rank_controls":
                self.roles.update(broken="pan",fresh="pan",cold="pan_cold",hold="hold",reset="reset")
        self.faces = {k:contest_face if self.contest and k not in ("prior","late") else rim_face
                      for k in self.roles}

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.test in ("rank","rank_controls") and k!="prior":
            self.rigs[k].edge_cost = .0002

    def waiting(self,t,k):
        if self.contest or self.test=="trace" or k in ("prior","late"):
            return Aligned.waiting(self,t,k)
        f = t.frames
        rule = k if k in ("wide","free","strict") else "gap"
        f.carry = f.track = Fall(f.track.blade,f.wrist_times,rule)
        Trace.waiting(self,t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        detector = t.frames.track
        if self.contest:
            cam = self.rigs[k].camera
            r["error_px"] = None if cam.reference is None else round(float(
                np.linalg.norm(cam.reference-np.r_[cam.origin,cam.r])),3)
            r.pop("trace")
            r.pop("wrist")
        r.update(blade=detector.blade.tolist(),context=detector.events,
                 edges=detector.edges,checks=detector.checks,
                 searches=getattr(detector,"searches",[]))


if __name__=="__main__":
    run_cli(__doc__,(*PANELS,*(p+"_grip" for p in PANELS)),Comparison)

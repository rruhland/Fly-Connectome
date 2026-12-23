"""Camera gap recovery with the same fixed Ready pose. Offline fake bus only."""
import numpy as np

from scripts.continual.bounce_rejoin import Rejoin
from scripts.continual.bounce_smear import Smear
from scripts.continual.bounce_rim import rim_face
from .arc_score import Comparison as Aligned
from .label_score import run_cli
from .trace_score import Comparison as Trace

PANELS = ("pilot","profile","finger","verify","controls","matched","equal")


class Comparison(Aligned):
    def __init__(self,study):
        super().__init__("aligned_grip" if study.endswith("_grip") else "aligned")
        self.panel = study.removesuffix("_grip")
        self.roles = dict.fromkeys(("prior","relative","paired","wrist"),"pan")
        if self.panel in ("matched","equal"):
            self.roles = dict.fromkeys(("prior","relative"),"pan")
        if self.panel=="profile":
            self.roles = dict.fromkeys(("prior","relative","single","fast"),"pan")
        if self.panel=="finger":
            self.roles = dict.fromkeys(("prior","relative","guard","veto"),"pan")
        if self.panel in ("verify","controls"):
            self.roles = dict(prior="pan",relative="pan",guard="pan",screen="pan",frozen="pan_frozen")
            if self.panel=="controls":
                self.roles.update(cold="pan_cold",broken="pan",fresh="pan",hold="hold",reset="reset")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def placement(self,camera,k):
        super().placement(camera,k)
        self.rigs[k].wrist_color = True
        if self.panel in ("verify","controls","matched") and k!="prior":
            self.rigs[k].edge_cost = .001

    def waiting(self,t,k):
        if k=="prior" or self.panel=="matched":
            return super().waiting(t,k)
        f = t.frames
        if self.panel=="pilot":
            detector = Rejoin(f.track.blade,f.wrist_times,k if k!="relative" else "both")
        else:
            rule = {"profile":"dual","finger":"flank"}.get(self.panel,"check")
            if k in ("single","fast","guard","veto","screen"):
                rule = k
            detector = Smear(f.track.blade,f.wrist_times,rule)
        f.carry = f.track = detector
        Trace.waiting(self,t,k)

    def outcome(self,t,k,r):
        # Never feed pose updates into the next attempt in this study.
        assert not np.any(self.setups[k].offset)
        r["rest"] = any(f[-2] for f in t.trace)
        r["skipped"] = len(t.frames.track.skipped)
        if hasattr(t.frames.track,"probes"):
            r["probes"] = t.frames.track.probes
            r["blocked"] = len(t.frames.track.blocked)
        if self.panel.startswith("pilot"):
            r.update(trace=t.trace,wrist=t.frames.wrist_times[:len(t.trace)])


if __name__=="__main__":
    run_cli(__doc__,(*PANELS,*(p+"_grip" for p in PANELS)),Comparison)

"""Compare pitch allocation on matched numeric or rendered fake-bus drops."""
from scripts.continual.bounce_leverage import Allocation
from scripts.continual.bounce_rim import rim_face
from .capacity_score import Comparison as Drives
from .carry_score import Comparison as Current
from .label_score import run_cli


class Comparison(Current):
    def __init__(self,study):
        super().__init__("turn" if study=="turn" else "still")
        self.late = study!="pilot"
        if study=="pilot":
            self.roles.update(strong="pan",before="pan",after="pan",fixed="pan",rotated="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",hold="hold",
                              reset="reset",fixed="pan",rotated="pan")
        if study=="confirm":
            self.roles.update(frozen="pan_frozen",broken="pan",fixed="pan",rotated="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def context_enabled(self,k):
        return True

    def profiles(self,profiles):
        return profiles

    def waiting(self,t,k):
        if k in self.rigs:
            super().waiting(t,k)
        else:
            Drives.waiting(self,t,k)

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is None or k=="prior":
            return
        mode = k if k in ("strong","fixed","rotated") else "weak"
        phase = "after" if self.late or k=="after" else "before" if k=="before" else "all"
        t.pitch_projection = Allocation(t.window,t.follow,mode,phase)

    def outcome(self,t,k,r):
        if k in self.rigs:
            super().outcome(t,k,r)
        else:
            Drives.outcome(self,t,k,r)
        r["allocation"] = t.pitch_projection.mean() if t.pitch_projection else None


if __name__=="__main__":
    run_cli(__doc__,("pilot","check","confirm","pair","turn"),Comparison)

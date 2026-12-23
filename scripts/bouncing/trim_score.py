"""Test measured or predicted pitch correction against Ready on the fake bus."""
from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_trim import Trim, ResetFlight
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .trace_score import Comparison as Trace
from .unwind_score import Comparison as Ready


class Comparison(Ready):
    def __init__(self,study):
        super().__init__(study if study in ("varied","physics") else "bump" if study=="turn" else "verify")
        self.roles = dict(prior="pan",relative="pan")
        self.controller = Trim if study=="pilot" else ResetFlight
        self.study_mode = study
        if study=="current":
            self.roles.update(fast="pan",gentle="pan",binary="pan",weak="pan",proven="pan")
        if study=="timing":
            self.roles.update(early="pan",later="pan",short="pan",long="pan",proven="pan")
        if study=="pilot":
            self.roles.update(observed="pan",target="pan",soft="pan",strong="pan",far="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",reset="reset",
                              hold="hold",always="pan")
        if study=="test":
            self.roles.update(frozen="pan_frozen",fresh="pan")
        if study=="confirm":
            self.roles.update(frozen="pan_frozen",fresh="pan",cold="pan_cold",reset="reset",hold="hold")
        if study in ("varied","turn","physics"):
            self.roles.update(gentle="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def configure(self,t,k):
        Drives.configure(self,t,k)
        if t.window is None:
            return
        if k=="prior":
            t.use_unload()
        else:
            mode = k
            if self.study_mode in ("check","test") and k!="always":
                mode = "proven"
            elif self.study_mode=="current":
                mode = "current" if k=="relative" else k
            elif self.study_mode in ("confirm","repeat","varied","turn","physics") and k!="gentle":
                mode = "fast"
            if mode=="fast":
                t.use_unload(rebound=True)
            else:
                t.pitch_projection = self.controller(t.window,t.follow,t.center,lambda:t.session.last,mode)

    def waiting(self,t,k):
        if k in self.rigs:
            t.frames.use_detach()
            Trace.waiting(self,t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["when"] = getattr(t.pitch_projection,"when",[])
        r["corrected"] = getattr(t.pitch_projection,"corrected",len(r["when"]))
        r["peak"] = getattr(t.pitch_projection,"peak",None)


if __name__=="__main__":
    run_cli(__doc__,("pilot","timing","check","current","test","pair","confirm","repeat","turn","varied","physics"),Comparison)

"""Test one additional hand comparison in matched rendered drops."""
from scripts.continual.bounce_rim import rim_face
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .trace_score import Comparison as Trace
from .unwind_score import Comparison as Ready


class Comparison(Ready):
    def __init__(self,study):
        super().__init__("bump" if study=="turn" else "varied" if study=="varied" else "verify")
        self.roles = dict(prior="pan",relative="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",reset="reset",hold="hold")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        if len({b.fps for b in profiles.values()})!=1:
            raise ValueError("Use --fps with rendered frames")
        return super().profiles(profiles)

    def configure(self,t,k):
        Drives.configure(self,t,k)
        if t.window is not None:
            t.use_unload()

    def waiting(self,t,k):
        if k=="prior":
            t.frames.use_carry()
        else:
            t.frames.use_detach()
        Trace.waiting(self,t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["checks"] = getattr(t.frames.track,"checks",[])
        r["blocked"] = sum(map(t.frames.track.challenge,r["context"]))


if __name__=="__main__":
    run_cli(__doc__,("pair","check","varied","turn"),Comparison)

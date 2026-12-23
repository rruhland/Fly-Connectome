"""Test the paddle rim fit in closed loop on two rendered cameras."""
import numpy as np

from scripts.continual.bounce_rim import rim_face
from .label_score import run_cli
from .palette_score import instrument
from .registration_score import CameraTurn
from .trace_score import Comparison as Trace


class Comparison(Trace):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",hold="hold",reset="reset",fresh="pan")
        if study=="turn":
            self.roles.update(frozen="pan_frozen")
        self.faces = {k:rim_face for k in self.roles if k!="prior"}

    def profiles(self,profiles):
        if len({body.fps for body in profiles.values()})!=1:
            raise ValueError("Use --fps to render the camera streams")
        return profiles

    def placement(self,camera,k):
        if k!="prior":
            # Charge the candidate path for extra CPU time.
            capture = camera.capture
            def cost(t,world):
                stream = camera.rows["table"]
                old = stream[-1] if stream else None
                capture(t,world)
                if stream and stream[-1] is not old:
                    stream[-1]["processed"] += .0005
            camera.capture = cost
        if self.study=="turn":
            # Same physical drop in every arm, independent of guide position.
            rig = self.rigs[k] = CameraTurn(camera,new=True,when=.235)
            instrument(rig,"orange",True)
        else:
            super().placement(camera,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        c = self.rigs[k].camera
        r["error_px"] = None if c.reference is None else round(float(
            np.linalg.norm(c.reference-np.r_[c.origin,c.r])),2)


if __name__=="__main__":
    run_cli(__doc__,("pilot","check","turn"),Comparison)

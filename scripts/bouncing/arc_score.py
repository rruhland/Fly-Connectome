"""Compare optical response and first flight slope on matched virtual drives."""
import numpy as np

from scripts.continual.bounce_chord import estimate
from scripts.continual.bounce_rim import rim_face
from .label_score import run_cli
from .plumb_score import Comparison as PlumbPanel
from .registration_audit import project


CONTROLS = {"controls":"confirm","transfer":"new_grip"}
ALIGNED = {"aligned":"turn_view","aligned_grip":"turn_grip"}
TRACE = {"trace":"aligned","trace_grip":"aligned_grip"}
VALIDATE = {**ALIGNED,"shift":"turn_view","shift_grip":"turn_grip","slow":"weak_warp",
            "static":"display","grip":"changed_view"}
MODES = ("confirm","new_grip","sluggish","camera","display","changed_view","turn_view",
         "turn_grip","weak_warp",*CONTROLS,*VALIDATE,*TRACE)


class Comparison(PlumbPanel):
    def __init__(self,study):
        self.trace_only = study in TRACE
        study = TRACE.get(study,study)
        super().__init__(CONTROLS.get(study,VALIDATE.get(study,study)))
        self.aligned = study in ALIGNED
        self.roles = dict.fromkeys(("prior","relative","motion","flight","combined"),"pan")
        if study in CONTROLS or study in VALIDATE:
            self.roles = dict(prior="pan",relative="pan",combined="pan",frozen="pan_frozen")
            if study in CONTROLS:
                self.roles.update(broken="pan",fresh="pan",cold="pan_cold",hold="hold",reset="reset")
        if self.trace_only:
            self.roles = dict(relative="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if self.trace_only:
            r.update(trace=t.trace,blade=t.frames.track.blade.tolist(),
                     edges=t.frames.track.edges,skipped=t.frames.track.skipped)

    def vary_world(self,camera,k):
        super().vary_world(camera,k)
        if self.aligned:
            if not hasattr(camera,"render"):
                raise ValueError("The aligned panels require --fps")
            # The same projected ball drives visibility, hand placement,
            # shutter history and evaluation. No truth enters the tracker.
            camera.ball_center = self.setups[k].image

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.aligned:
            def expected(points):
                warp = self.rigs[k].warp
                if warp is None:
                    return points.mean(axis=0)
                xy = project(warp,np.vstack([points.T,np.ones(len(points))]))
                return xy.mean(axis=1)
            camera.expected_center = expected

    def fixture(self,k,begin,index,body,counts):
        s = super().fixture(k,begin,index,body,counts)
        if index==0:
            self.sensors[k].mode = "rebound"
        return s

    def measurement(self,rows,active,enc,k):
        both = k in ("combined","frozen","broken","fresh","cold")
        return estimate(rows,active,enc,motion=both or k=="motion",flight=both or k=="flight")


if __name__=="__main__":
    run_cli(__doc__,MODES,Comparison)

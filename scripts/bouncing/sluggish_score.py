"""Simulate short opening lifts and lagged wrists against the same CL694 prior."""
from collections import deque
from dataclasses import replace

from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_sluggish import Sluggish, Opening, Recall
from scripts.continual.bounce_reuse import Reuse
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .trim_score import Comparison as Ready
from .plate_score import Body


def wrist_drives(rates):
    """Alternative fits to the same wrist trace, never visible to the policy."""
    grid = {"closest":(10.5,900,.060,.3),"slow_ramp":(10.5,80,.035,.1),
            "late":(11.,900,.085,.1),"gap":(11.,160,.025,1.)}
    return {f"{k}_{fps}":Body(fps,.039 if fps==20 else .024,lag,
                              (18,0,0,speed,19),a,slack,.04,.075)
            for k,(speed,a,lag,slack) in grid.items() for fps in sorted(rates)}


class Comparison(Ready):
    def __init__(self,study):
        panel = "physics" if study=="challenge" else study
        super().__init__(panel if panel in ("turn","varied","physics") else "repeat")
        self.study_mode = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="pilot":
            self.roles.update(later="pan",latest="pan",early_end="pan",skip="pan",light="pan")
        if study=="opening":
            self.roles.update(light="pan",full="pan",wrist="pan",upper="pan",local="pan")
        if study=="recall":
            self.roles.update(wrist="pan",gentle="pan",brief="pan",select="pan",reverse="pan")
        if study in ("test","check"):
            self.roles.update(wrist="pan",all_axes="pan",reverse="pan",frozen="pan_frozen",fresh="pan")
        if study=="fitted":
            self.roles.update(wrist="pan",all_axes="pan",frozen="pan_frozen")
        if study=="check":
            self.roles.update(cold="pan_cold",reset="reset",hold="hold")
        if study in ("confirm","trace","render"):
            self.roles.update(proposal="pan",frozen="pan_frozen",fresh="pan")
        if study in ("gate","challenge","transfer","arm"):
            self.roles.update(always="pan",frozen="pan_frozen",fresh="pan")
        if study=="gate":
            self.roles.update(cold="pan_cold",reset="reset",hold="hold")
        if study=="association":
            self.roles.update(broken="pan",frozen="pan_frozen",fresh="pan",cold="pan_cold",hold="hold")
        if study=="confirm":
            self.roles.update(cold="pan_cold",reset="reset",hold="hold")
        if study=="timing":
            self.roles.update(delivery="pan",drive="pan",combined="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        if self.study_mode in ("fitted","trace","arm","association","timing"):
            return wrist_drives({b.fps for b in profiles.values()})
        return super().profiles(profiles)

    def vary_world(self,camera,k):
        if self.study_mode!="timing":
            return super().vary_world(camera,k)
        if not hasattr(camera,"history") or camera.wrist is None:
            raise ValueError("Timing sensitivity requires rendered exposures with --fps")
        # Isolate latency without changing frame cadence, brightness, the
        # controller or the simulated release pose.
        if k in ("relative","combined"):
            length = max(1,round(camera.history.maxlen/2))
            camera.history = deque(maxlen=length)
            camera.wrist = deque(maxlen=length)
        if k in ("delivery","combined"):
            camera.body = replace(camera.body,delay=camera.body.delay-.015)
        if k=="drive":
            camera.drive_saving = .020

    def configure(self,t,k):
        Drives.configure(self,t,k)
        if t.window is None:
            return
        if k=="prior" and self.study_mode!="timing":
            t.use_unload(rebound=True)
        elif self.study_mode=="opening":
            t.pitch_projection = Opening(t.window,t.follow,t.center,lambda:t.session.last,k)
        elif self.study_mode=="pilot":
            t.pitch_projection = Sluggish(t.window,t.follow,t.center,lambda:t.session.last,k)
        elif self.study_mode in ("recall","test","check","fitted") or k=="proposal":
            mode = k if self.study_mode=="recall" or k in ("all_axes","wrist","reverse") else "select"
            if k=="proposal":
                mode = "all_axes"
            t.pitch_projection = Recall(t.window,t.follow,t.center,lambda:t.session.last,mode)
        else:
            conditional = self.study_mode not in ("confirm","trace","render","physics") and k!="always"
            if conditional:
                t.use_unload(rebound=True,reuse=True)
            else:
                t.pitch_projection = Reuse(t.window,t.follow,t.center,lambda:t.session.last,
                                           conditional=False)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        split = t.pitch_projection
        r["adjusted"] = getattr(split,"adjusted",None)
        r["reused"] = getattr(split,"reused",[])
        if t.active is not None:
            r["pitch"] = [[round(1000*(x["sampled"]-t.active)),
                          *[round(float(q),6) for q in x["q"][1:4]]]
                          for x in t.session.log if x["sampled"]>=t.active]


if __name__=="__main__":
    run_cli(__doc__,("pilot","opening","recall","fitted","pair","test","check","turn",
                     "varied","physics","confirm","trace","render","gate","challenge","transfer","arm",
                     "association","timing"),Comparison)

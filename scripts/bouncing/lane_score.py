"""Offline diagnostics for lateral escape on modeled paddles."""
import numpy as np

from scripts.continual.bounce_recenter import Recenter
from scripts.continual.bounce_reserve import Reserve
from scripts.continual.bounce_rim import rim_face
from .energy_score import Comparison as Drives
from .label_score import run_cli
from .relay_score import initialize_world


def record(world):
    """Project simulated motion onto the initial pitch and pan directions."""
    c,s = np.cos(world.home[0]),np.sin(world.home[0])
    axes = np.array([[s,c],[c,-s]])
    advance = world.advance
    rows = []
    def vector(v):
        return (1000*(axes@v[:2])).round(3).tolist()
    def step(t,q):
        n = len(world.events)
        advance(t,q)
        if n==len(world.events) and world.finished!="edge":
            return
        rows.append(dict(edge=world.finished=="edge",offset=vector(world.ball-world.blade),
                         blade=vector(world.blade),tilt=vector(world.normal),
                         velocity=vector(world.v),travel=np.degrees(q-world.home).round(4).tolist()))
    world.advance = step
    return rows


RAMPS = dict(timed="normal",constant="all",instant="quick",light="fast",wrist="trail")
LEAD = dict(lag="normal",gap="trail",fastest="quick",flat="all",speed="fast")
DEFER = dict(delay="normal",slow="trail",soon="quick",lower="all",high="fast")
CHECK = dict(check="normal",load="all",rapid="quick",flex="fast",fitted="trail",
             turn="normal",physics="normal",low="short",mixed="normal",responsive="quick")


class Comparison(Drives):
    def __init__(self,study):
        super().__init__({**RAMPS,**LEAD,**DEFER,**CHECK}.get(study,study))
        self.roles = dict(prior="pan",boost="pan",relative="pan",small="pan",full="pan",
                          reset_only="pan",roll="pan",pan="pan",both="pan")
        if study in RAMPS:
            self.roles = dict(prior="pan",boost="pan",relative="pan",ramp_zero="pan",ramp_high="pan",
                              ramp_hold="pan",ramp_low="pan",ramp_delay="pan")
        if study in LEAD:
            self.roles = dict(prior="pan",boost="pan",relative="pan",lead_delay="pan",
                              lead_half="pan",lead_wrist="pan",lead_adapt="pan",
                              lead_soft="pan",lead_transfer="pan")
        if study in DEFER:
            self.roles = dict(prior="pan",boost="pan",relative="pan",fixed="pan",swap="pan",
                              joint="pan",always="pan",uniform="pan",retain="pan")
        if study in CHECK:
            self.roles = dict(prior="pan",boost="pan",relative="pan",alone="pan",
                              frozen="pan_frozen",fresh="pan")
            if study in ("check","load","rapid","flex"):
                self.roles.update(fixed="pan",swap="pan",total="pan",broken="pan",
                                  reset="reset",cold="pan_cold",hold="hold")
        if study=="turn":
            self.study = "turn"
        if study=="physics":
            self.variant = "physics"
        self.experiment = study
        self.faces = dict.fromkeys(self.roles,rim_face)
        self.lanes = {}

    def profiles(self,profiles):
        return profiles if self.experiment=="turn" else super().profiles(profiles)

    def vary_world(self,camera,k):
        def start(world):
            self.lanes[k] = record(world)
        initialize_world(camera,start)
        super().vary_world(camera,k)

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is not None and k!="prior":
            args = t.window,t.follow,t.center,lambda:t.session.last,t.marks,t.frames.wrist_times
            rule = "ramp" if self.experiment in RAMPS and k=="relative" else k
            if self.experiment in LEAD and k=="relative":
                rule = "lead"
            if self.experiment in DEFER and k=="relative":
                rule = "defer"
            if self.experiment in CHECK and k not in ("fixed","swap","total","alone"):
                rule = "defer"
            t.pitch_projection = (Reserve(*args,rule="strong") if k=="boost"
                                  else Recenter(*args,mode=rule))

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["lane"] = self.lanes[k]
        r["boost"] = getattr(t.pitch_projection,"boost",[])
        r["adjustments"] = getattr(t.pitch_projection,"adjustments",[])


if __name__=="__main__":
    run_cli(__doc__,("normal","trail","all","fast","quick",*RAMPS,*LEAD,*DEFER,*CHECK),Comparison)

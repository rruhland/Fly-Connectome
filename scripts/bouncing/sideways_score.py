"""Offline Ready comparisons retaining the joint response across desk drops."""
import numpy as np

from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_sideways import Sideways, first_reading
from .arc_score import Comparison as Aligned
from .capacity_score import Comparison as Drives
from .label_score import run_cli

PANELS = ("repeat","second","sample","steer","tune","pixels","controls","fork","fork_view")


def track(world):
    """Evaluation-only diagnostics in the local pitch/roll basis."""
    s,c = np.sin(world.home[0]),np.cos(world.home[0])
    basis = np.array([[s,c],[-c,s]])
    measurements = []
    advance = world.advance
    def record(t,q):
        n = len(world.events)
        advance(t,q)
        if n==len(world.events) and world.finished!="edge":
            return
        lateral = basis@(world.ball-world.blade)[:2]
        speed = basis@world.v[:2]
        tilt = basis@world.normal[:2]
        measurements.append(dict(mm=np.round(1000*lateral,2).tolist(),
                                 velocity=np.round(1000*speed,2).tolist(),
                                 angle=np.round(np.rad2deg(tilt),3).tolist()))
    world.advance = record
    return measurements


class Comparison(Aligned):
    def __init__(self,study):
        self.grip = study.endswith("_grip")
        self.panel_name = study.removesuffix("_grip")
        self.numeric = self.panel_name in ("sample","steer","tune","controls","fork")
        self.fork = self.panel_name in ("fork","fork_view")
        super().__init__(("new_grip" if self.grip else "confirm") if self.numeric else
                         ("aligned_grip" if self.grip else "aligned"))
        self.roles = dict(prior="pan",relative="pan",legacy="pan")
        if self.panel_name=="sample":
            self.roles = dict(relative="pan")
        if self.panel_name=="steer":
            self.roles = dict.fromkeys(("prior","relative","base","pitch","both","face"),"pan")
        if self.panel_name=="tune":
            self.roles = dict.fromkeys(("prior","relative","neutral","partial","refine"),"pan")
        if self.panel_name in ("pixels","controls"):
            self.roles = dict(prior="pan",relative="pan",frozen="pan_frozen")
            if self.panel_name=="controls":
                self.roles.update(fresh="pan",broken="pan",cold="pan_cold",reset="reset",hold="hold")
        if self.fork:
            # "reverse" is reserved by equilibrium_score for a feedback ablation.
            self.roles = dict.fromkeys(("prior","relative","inverted","neutral"),"pan")
        self.faces = {k:rim_face if k=="prior" and self.panel_name in ("repeat","second")
                      else contest_face for k in self.roles}
        self.impacts = {}

    def history(self,memory,weights):
        if self.fork:
            # Exactly the unmodified Ready's completed history on every draw.
            # Each learner copies the supplied inverse moments before fitting.
            for k in self.roles:
                memory[k] = memory["prior"]
                weights[k] = weights["prior"]
                if "prior" in self.previous:
                    self.previous[k] = self.previous["prior"]
                else:
                    self.previous.pop(k,None)

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.panel_name=="repeat":
            self.rigs[k].edge_cost = .0002

    def vary_world(self,camera,k):
        super().vary_world(camera,k)
        self.impacts[k] = track(self.setups[k].world)

    def configure(self,t,k):
        super().configure(t,k)
        t.carried = k in self.previous
        if t.window is not None:
            if not t.carried:
                assert not np.any(t.window.penalty)
            t.initial_lead = t.window.lead()
            if (self.fork or self.panel_name in ("steer","tune","pixels","controls")) and k!="prior":
                mode = k if k in ("base","pitch","both","face","neutral","partial","refine") else "roll"
                if k=="inverted":
                    mode = "reverse"
                t.pitch_projection = Sideways(
                    t.pitch_projection,t.samples,t.marks,t.frames.outlines,t.session.log,
                    lambda:t.session.last,mode)

    def outcome(self,t,k,r):
        # Leave pose adaptation off. Preserve the same attempted home and
        # transfer the response bank independently of the inverse memory.
        assert not np.any(self.setups[k].offset)
        if k!="legacy":
            Drives.outcome(self,t,k,r)
        r.update(carried=getattr(t,"carried",False),lead=getattr(t,"initial_lead",None),
                 impacts=self.impacts[k])
        if isinstance(t.pitch_projection,Sideways):
            r["steer"] = t.pitch_projection.reading
        if self.fork:
            mode = "roll" if k=="prior" else t.pitch_projection.mode
            replay = first_reading(dict(active=t.active,table_outlines=t.frames.outlines,
                                        samples=t.samples,marks=t.marks,exchanges=t.session.log),mode)
            if k!="prior":
                assert replay==r["steer"],(k,replay,r["steer"])
            r["shadow"] = replay


if __name__=="__main__":
    run_cli(__doc__,(*PANELS,*(p+"_grip" for p in PANELS)),Comparison)

"""Measure pitch origin changes during recovery in simulation."""
from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_reach import Opening, Reach, replay
from scripts.continual.bounce_sideways import first_reading
from .label_score import run_cli
from .sideways_score import Comparison as Previous

PANELS = ("pilot","timing","controls","pixels","fork","fork_view")


class Comparison(Previous):
    def __init__(self,study):
        group = study.removesuffix("_grip")
        if group not in PANELS:
            raise ValueError("Unknown comparison")
        pixels = group in ("pixels","fork_view")
        super().__init__(("pixels" if pixels else "controls")+
                         ("_grip" if study.endswith("_grip") else ""))
        self.panel_name = "reach"
        self.check_encoder = group in ("fork","fork_view")
        self.shared = group in ("pilot","timing","fork","fork_view")
        self.optical = group=="pilot"
        self.roles = dict(prior="pan",relative="pan")
        if self.optical:
            self.roles.update(inverted="pan",fixed="pan",slide="pan",positive="pan")
        elif self.shared:
            self.roles.update(inverted="pan",fixed="pan",half="pan",local="pan")
        else:
            self.roles.update(frozen="pan_frozen")
            if not pixels:
                self.roles.update(broken="pan",fresh="pan",cold="pan_cold",reset="reset",hold="hold")
        self.faces = dict.fromkeys(self.roles,contest_face)

    def history(self,memory,weights):
        if self.shared:
            for k in self.roles:
                memory[k] = memory["prior"]
                weights[k] = weights["prior"]
                if "prior" in self.previous:
                    self.previous[k] = self.previous["prior"]
                else:
                    self.previous.pop(k,None)

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is not None and k!="prior":
            if self.optical:
                t.pitch_projection = Reach(t.pitch_projection,t.samples,t.marks,t.frames.outlines,
                                           t.session.log,lambda:t.session.last,t.lift_range,k)
            else:
                t.pitch_projection = Opening(t.pitch_projection,lambda:t.session.last,t.window,
                                             t.lift_range,k if self.shared else "relative")
            t.lift_range = t.pitch_projection

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if isinstance(t.pitch_projection,(Reach,Opening)):
            r["steer"] = t.pitch_projection.reading
            r["bias"] = t.pitch_projection.bias.tolist()
        if self.check_encoder:
            r["encoder"] = replay(dict(active=t.active,exchanges=t.session.log))
        if self.optical:
            r["shadow"] = first_reading(dict(active=t.active,table_outlines=t.frames.outlines,
                                             samples=t.samples,marks=t.marks,
                                             exchanges=t.session.log),"pitch")
            if k!="prior" and r["shadow"]!=r["steer"]:
                raise ValueError("Offline cue differs from causal decision")


if __name__=="__main__":
    run_cli(__doc__,(*PANELS,*(p+"_grip" for p in PANELS)),Comparison)

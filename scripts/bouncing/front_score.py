"""Compare early camera evidence without changing the simulated drive."""
from scripts.continual.bounce_edge import Edge
from scripts.continual.bounce_rim import rim_face
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .sluggish_score import Comparison as Previous, wrist_drives
from .trace_score import Comparison as Trace


class Comparison(Previous):
    def __init__(self,study):
        variant = {"moved":"turn","delay":"varied","clutter":"turn","equal":"varied"}.get(study,study)
        super().__init__(variant if variant in ("turn","varied") else "pair")
        self.panel = study
        if study in ("pilot","wrist"):
            self.roles.update(blur="pan",context="pan")
        if study in ("test","weak"):
            self.roles.update(retreat="pan",frozen="pan_frozen",fresh="pan")
        if study in ("gate","delay","moved","clutter"):
            self.roles.update(always="pan")
        if study in ("check","arm","controls"):
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",
                              broken="pan",reset="reset",hold="hold")
        if study in ("guard","delay","clutter"):
            self.roles.update(filtered="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        rates = {b.fps for b in profiles.values()}
        if len(rates)!=1:
            raise ValueError("Use --fps to render exposures")
        if self.panel in ("wrist","arm","weak"):
            return wrist_drives(rates)
        return super().profiles(profiles)

    def configure(self,t,k):
        Drives.configure(self,t,k)
        if t.window is not None:
            t.use_unload(rebound=True,reuse=True)
        if (k=="filtered" or (self.panel in ("gate","delay","moved","controls","clutter","guard","arm","equal")
                and k not in ("prior","always") and t.pitch_weight)):
            t.frames.track.enabled = False

    def placement(self,camera,k):
        super().placement(camera,k)
        self.rigs[k].edge_color = k!="prior"
        if self.panel=="delay" and k!="prior":
            # Stress a further millisecond of processing on every frame.
            self.rigs[k].edge_cost = .001

    def waiting(self,t,k):
        if k=="prior":
            return super().waiting(t,k)
        f = t.frames
        if k in ("blur","context","retreat"):
            f.carry = f.track = Edge(f.track.blade,timing=f.wrist_times,mode=k)
        else:
            f.use_edge()
        f.track.filter_jumps = self.panel in ("clutter","delay","arm","guard","equal")
        Trace.waiting(self,t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["edges"] = getattr(t.frames.track,"edges",[])
        r["skipped"] = getattr(t.frames.track,"skipped",[])


if __name__=="__main__":
    run_cli(__doc__,("pilot","wrist","check","arm","pair","turn","varied","test","weak",
                     "gate","delay","moved","controls","clutter","guard","equal"),Comparison)

"""Fork the same completed Ready history before each simulated drop."""
from types import SimpleNamespace

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_donor import Donor, unscored
from scripts.continual.bounce_rim import rim_face
from .front_score import Comparison as Front
from .label_score import run_cli
from .sluggish_score import wrist_drives
from .trace_score import Comparison as Trace


CHECKPOINT = ("archive","loaded")


class Comparison(Front):
    def __init__(self,study,*,stored=None):
        super().__init__("guard")
        self.study = study
        self.roles = dict(prior="pan",relative="pan",new_motor="pan",new_window="pan",
                          new_pitch="pan",restart="pan")
        self.donor = None
        self.stored = stored
        if (stored is not None)!=(study in CHECKPOINT):
            raise ValueError("Expected a checkpoint only for archive or loaded")
        if stored is not None:
            self.roles = dict(prior="pan",relative="pan",unscored="pan")
        if study in ("credit","weak"):
            self.donor = Donor()
            self.roles = dict(prior="pan",relative="pan",new_motor="pan",older="pan",
                              single="pan",rotated="pan",unscored="pan")
        if study in ("controls","wrist"):
            self.roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        if self.study in ("wrist","weak","loaded"):
            return wrist_drives({b.fps for b in profiles.values()})
        return profiles

    def history(self,memory,weights):
        if self.stored is not None:
            # Independent first drops after opening Ready with a local checkpoint.
            self.previous.clear()
            weights.update(dict.fromkeys(self.roles,0.))
            memory.update(prior=self.stored,relative=None,unscored=unscored(self.stored))
            return
        # Only prior contributes history. Competitive copies the moments and
        # Window subtracts column minima into a new array on construction.
        for k in self.roles:
            if k=="prior":
                continue
            if k in memory:
                memory[k] = None if k in ("relative","new_motor") else memory["prior"]
            weights[k] = 0. if k in ("relative","new_pitch","restart") else weights["prior"]
            self.previous[k] = (None if k in ("relative","new_window","restart")
                                else self.previous.get("prior"))
        if self.donor is not None:
            memory.update(self.donor.alternatives(memory["prior"]))

    def waiting(self,t,k):
        t.frames.use_edge()
        Trace.waiting(self,t,k)

    def placement(self,camera,k):
        super().placement(camera,k)
        self.rigs[k].edge_color = True

    def configure(self,t,k):
        super().configure(t,k)
        t.frames.track.enabled = t.pitch_weight==0.
        if self.donor is not None and k=="prior":
            from scripts.continual.shared_moments import Joint
            learner = t.drop.learner
            if t.initial_memory is None:
                self.table = SimpleNamespace(prior=(None,learner.model.gram.copy(),learner.model.rhs.copy()),
                                             stride=learner.stride)

            def make(memory,broken):
                p = SimpleNamespace(model=Joint(self.table,"carry"))
                return Competitive(p,memory,broken=broken)

            self.finish = self.donor.watch(learner,make)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        if self.donor is not None and k=="prior":
            self.finish()
        r["inherited"] = t.initial_memory.updates if t.initial_memory is not None else 0
        r["response_prior"] = bool(t.window is not None and t.window.penalty.any())


if __name__=="__main__":
    run_cli(__doc__,("split","controls","wrist","credit","weak",*CHECKPOINT),
            Comparison,checkpoint_studies=CHECKPOINT)

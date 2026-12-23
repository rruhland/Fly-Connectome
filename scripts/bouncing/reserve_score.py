"""Offline comparison of short-flight recovery using the acknowledged opening."""
from scripts.continual.bounce_reserve import Reserve
from scripts.continual.bounce_rim import rim_face
from .energy_score import Comparison as Drives
from .label_score import run_cli


DRIVES = dict(steady="normal",shorter="all",rapid="quick",rate="fast",
              verify="normal",heavy="all",low="short",bright="quick",speed="fast",
              turn="normal",physics="normal",fitted="trail")


class Comparison(Drives):
    def __init__(self,study):
        super().__init__(DRIVES.get(study,study))
        self.experiment = study
        self.roles = dict(prior="pan",relative="pan",early="pan",late="pan",light="pan",strong="pan")
        if study in ("steady","shorter","rapid","rate"):
            self.roles = dict(prior="pan",relative="pan",scaled="pan",loss="pan")
        elif study in DRIVES:
            self.roles = dict(prior="pan",relative="pan",frozen="pan_frozen",fresh="pan")
            if study in ("verify","heavy","bright"):
                self.roles.update(cold="pan_cold",reset="reset",hold="hold",broken="pan")
        if study=="turn":
            self.study = "turn"
        if study=="physics":
            self.variant = "physics"
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        return profiles if self.experiment=="turn" else super().profiles(profiles)

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is not None and k!="prior":
            rule = k
            if self.experiment in DRIVES and k not in ("scaled","loss"):
                rule = "strong"
            t.pitch_projection = Reserve(t.window,t.follow,t.center,lambda:t.session.last,
                                         t.marks,t.frames.wrist_times,rule=rule)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["boost"] = getattr(t.pitch_projection,"boost",[])


if __name__=="__main__":
    run_cli(__doc__,("short","all","fast","quick","normal","trail",*DRIVES),Comparison)

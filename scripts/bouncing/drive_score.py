"""Desk 29. Test CL694's normal velocity mapping with simulated servos only."""
from scripts.continual.bounce_effort import opening_gain
from .capacity_score import Comparison as Drives
from .label_score import run_cli


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study in ("later","first"):
            self.roles.update(zero="pan",half="pan",strong="pan",high="pan")
        elif study=="onset":
            self.roles.update(one="pan",double="pan",second="pan",after="pan")
        elif study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",hold="hold",reset="reset")
        elif study=="adapt":
            self.roles.update(local="pan",opposite="pan",fixed="pan",rotated="pan",frozen="pan_frozen")
        elif study=="verify":
            self.roles.update(frozen="pan_frozen",fixed="pan",fresh="pan")

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is None:
            return
        p = t.drop.player
        drive = p.effect[0].copy()
        read = p.read
        t.effort = []
        def request(q):
            gain = 1.
            if k!="prior" and t.follow.seen==(self.study=="later"):
                gain = dict(zero=0.,half=.5,strong=2.5,high=4.).get(k,1.5)
                if self.study in ("adapt","verify"):
                    gain = opening_gain(t.window,"carry" if k in ("relative","frozen","fresh") else k)
                if self.study=="onset" and k!="relative":
                    gain = dict(one=1.5 if p.tick<5 else 1.,double=2.5 if p.tick<5 else 1.,
                                second=1.5 if p.tick<7 else 1.,after=1.5 if p.tick>=5 else 1.)[k]
            p.effect[0] = drive*gain
            try:
                action = read(q)
                t.effort.append([p.tick,bool(t.follow.seen),round(float(p.drive_log[-1][2]),3),gain])
                return action
            finally:
                p.effect[0] = drive
        p.read = request

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["effort"] = getattr(t,"effort",[])


if __name__=="__main__":
    run_cli(__doc__,("later","first","onset","check","pair","adapt","verify"),Comparison)

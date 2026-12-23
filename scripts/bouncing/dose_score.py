"""Limit additional pitch travel after actual lift using simulated feedback."""
from scripts.continual.bounce_dose import taper
from .label_score import run_cli
from .capacity_score import Comparison as Drives


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.roles = dict(prior="pan",relative="pan")
        self.study = study
        if study in ("strong","quick"):
            self.mode = study
        if study in ("pilot","strong","quick"):
            self.roles.update(early="pan",late="pan",stop="pan",axis="pan",target="pan",fixed="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold",fresh="pan")

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is None or k=="prior":
            return
        choose = t.choose
        mode = k if k in ("early","late","stop","axis","target","fixed") else "measured"
        def step(q,ref):
            action = choose(q,ref)
            if t.active is None:
                return action
            return taper(t.window,ref,action,mode)
        t.choose = step


if __name__=="__main__":
    run_cli(__doc__,("pilot","strong","quick","pair","check"),Comparison)

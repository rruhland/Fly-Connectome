"""Desk 31. Test delayed endpoint credit on the offline desk panel."""
from scripts.continual.bounce_horizon import align
from .capacity_score import Comparison as Drives
from .label_score import exchanges, run_cli


class Comparison(Drives):
    def __init__(self, study):
        super().__init__("base")
        self.roles = dict(prior="pan", relative="pan")
        if study == "pilot":
            self.roles.update(one="pan", three="pan", recent="pan", labels="pan",
                              frozen="pan_frozen")
        elif study == "check":
            self.roles.update(recent="pan", labels="pan", frozen="pan_frozen",
                              fresh="pan", cold="pan_cold", hold="hold", reset="reset")

    def configure(self, t, k):
        super().configure(t, k)
        if t.window is not None and self.roles[k] == "pan" and k != "prior":
            mode = k if k in ("recent", "labels") else "aligned"
            align(t.drop.learner, dict(one=1, three=3).get(k, 2), mode)

    def outcome(self, t, k, r):
        super().outcome(t, k, r)
        if t.contrast is not None:
            r["lift_proposals"] = t.contrast.lift_report(t.session.log, t.active)
        if k == "prior":
            r["feedback"] = exchanges(t.session.log, t.active)


if __name__ == "__main__":
    run_cli(__doc__, ("pilot", "pair", "check"), Comparison)

"""Evaluate first-crossing estimates after the simulated controller has stopped."""
from scripts.continual.bounce_intercept import crossing
from .label_score import run_cli
from .sync_score import Comparison as Sync


class Comparison(Sync):
    def __init__(self,study):
        super().__init__("delay" if study=="combined" else study)
        self.turn = study=="combined"

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.turn:
            self.rigs[k].start = .735

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["crossing"] = crossing(r["approach"],r["sync"],t.active,t.session.log,t.last_feedback,t.views.arm)


if __name__=="__main__":
    run_cli(__doc__,("fixed","moving","delay","combined"),Comparison)

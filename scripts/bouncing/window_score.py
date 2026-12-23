"""Desk 22. Predict when a new lift can affect speed. No device access."""
import numpy as np

from scripts.continual.bounce_follow import Follow
from scripts.continual.bounce_fall import approach
from scripts.continual.bounce_window import Window
from .label_score import run_cli


class Comparison:
    def __init__(self,study):
        self.full = study in ("peak","light")
        self.roles = dict(prior="pan",relative="pan")
        if study=="pilot":
            self.roles.update(short="pan",long="pan",reverse_timing="pan",direct="pan")
        elif study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",broken="pan",
                              fresh="pan",hold="hold",reset="reset",direct="pan",fixed="pan",
                              local="pan",rotated="pan")
        elif study=="render":
            self.roles.update(frozen="pan_frozen",direct="pan",fixed="pan")
        elif self.full:
            self.roles.update(fixed="pan",frozen="pan_frozen",local="pan",rotated="pan")
            if study=="peak":
                self.roles.update(fresh="pan",broken="pan",cold="pan_cold",hold="hold",reset="reset")
        elif study!="pair":
            raise ValueError("Unknown timing study")
        self.previous = {}

    def configure(self,t,k):
        if t.lift_range is None:
            return
        p = t.drop.player
        # The frozen and cold comparisons already have the same Follow
        # wrapper installed by the evaluator, without a trial attribute.
        follow = t.follow or p.update.__self__
        if not isinstance(follow,Follow):
            raise ValueError("Expected a matched flight clock")
        live = (self.full and k in ("relative","frozen","fresh","cold","broken")) or k=="direct"
        if live:
            t.follow = follow
            t.use_window(self.previous.get(k))
            body = t.window
        else:
            body = Window(t.home,t.limits,p.arm.tangent(t.home),self.previous.get(k))
        t.response_model = body
        t.arrivals = []
        choose,ack = t.choose,t.acknowledge
        update = p.update
        def arrival(packet):
            t.arrivals.append([round(1000*(t.session.last-t.active)),round(float(packet[0]-p.tick),3),
                               round(follow.ticks,3)])
            update(packet)
        p.update = arrival
        def decide(q,ref):
            if t.active is not None:
                body.observe(q,ref)
                if k!="prior":
                    mode = k if k in ("rotated","local","fixed") else "carry"
                    peak = body.peak(mode)
                    lead = peak if self.full else dict(short=2.,long=6.,
                                                       reverse_timing=11.-peak).get(k,peak-3.)
                    follow.ticks = float(np.clip(lead,0.,8.))
            return choose(q,ref)
        def confirm(issued):
            ack(issued)
            if t.active is not None:
                body.acknowledge(issued)
        if not live:
            t.choose,t.acknowledge = decide,confirm
        t.predictions = {key:body.curve(key).round(6).tolist() for key in ("fixed","carry","rotated")}
        t.probe = body.probe.tolist()
        t.vertical = body.vertical.tolist()

    def outcome(self,t,k,r):
        if not hasattr(t,"response_model"):
            return
        if t.response_model.samples and k!="fresh":
            self.previous[k] = t.response_model.export()
        if k=="prior":
            r["approach"] = approach(t.samples,t.center,t.active)
            r.update(predictions=t.predictions,probe=t.probe,vertical=t.vertical,arrivals=t.arrivals)


if __name__=="__main__":
    run_cli(__doc__,("pilot","pair","render","check","peak","light"),Comparison)

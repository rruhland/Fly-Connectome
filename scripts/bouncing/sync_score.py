"""Estimate timestamp offsets after simulated motion, without exposing truth."""
from collections import deque
from dataclasses import replace

import numpy as np

from scripts.continual.bounce_fall import approach
from scripts.continual.bounce_sync import registration
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .plate_score import DT


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.lags = {}
        if study in ("carry","change"):
            self.roles = dict(prior="pan",relative="pan",fixed="pan",frozen="pan_frozen")
        self.estimates = {k:deque(maxlen=3) for k in self.roles}

    def profiles(self,profiles):
        if len({body.fps for body in profiles.values()})!=1:
            raise ValueError("Specify --fps 20 or --fps 30 to render both cameras")
        if self.study in ("delay","change"):
            # Change transport lag without changing frame rate or actuation.
            return {k:replace(b,delay=(.011,.066,.037)[i%3]) for i,(k,b) in enumerate(profiles.items())}
        return profiles

    def configure(self,t,k):
        super().configure(t,k)
        history = self.estimates[k]
        t.advance_ticks = 0.
        if len(self.roles)==1 or k=="prior" or not history or t.window is None:
            return
        # Intervene on the player's clock, never on the marks used for fitting.
        # ExposureClock already projects a fraction of the frame interval.
        p = t.drop.player
        update = p.update
        def earlier(packet):
            if not t.advance_ticks and len(t.samples)>=5:
                period = np.median(np.diff([s["stamp"] for s in t.samples[-10:]]))
                lag = 1.25*period if k=="fixed" else .001*np.median(history)
                t.advance_ticks = float(np.clip(60*(lag-.45*period),0.,3.))
            deadline,xy,velocity = packet
            update((deadline-t.advance_ticks,xy,velocity))
        p.update = earlier

    def placement(self,camera,k):
        # Match the center of the table blade exposure to the shutter
        # integration already used by the ball. Retain original pixel noise.
        n = camera.history.maxlen
        history = deque(maxlen=n)
        capture,render = camera.capture,camera.render
        def sample(t,world):
            history.append(camera.scale*np.array([camera.horizontal@world.blade[:2],-world.blade[2]]))
            capture(t,world)
        def blur(blade,*args):
            if history:
                blade = blade+np.mean(history,axis=0)-history[-1]
            return render(blade,*args)
        camera.render = blur
        camera.capture = sample
        self.lags[k] = camera.body.delay+(n-1)*DT/2
        super().placement(camera,k)
        if self.study in ("turn","moving"):
            self.rigs[k].start = .735

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        prediction = approach(t.samples,t.center,t.active)
        args = (t.samples,t.marks,t.active,t.frames.track.blade,t.session.log,t.last_feedback,t.views.arm)
        loose = registration(*args,strict=False)
        sync = loose if self.study in ("still","turn") else registration(*args)
        history = self.estimates[k]
        prior = round(float(np.median(history))) if history else None
        if sync is not None:
            history.append(sync["delay_ms"])
        if len(self.roles)>1:
            r["advance_ticks"] = getattr(t,"advance_ticks",0.)
        r.update(sync=sync,prior_ms=prior,approach=prediction,truth_ms=round(1000*self.lags[k]))
        if self.study not in ("still","turn"):
            r.update(loose=loose)


if __name__=="__main__":
    run_cli(__doc__,("still","turn","fixed","moving","delay","carry","change"),Comparison)

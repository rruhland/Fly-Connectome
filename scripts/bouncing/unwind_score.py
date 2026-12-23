"""Compare observed and predicted pitch recovery on the fake bus only."""
from dataclasses import replace

import numpy as np

from scripts.continual.bounce_leverage import Allocation
from scripts.continual.bounce_rim import rim_face
from scripts.continual.bounce_unwind import Early, Unwind
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .leverage_score import Comparison as Previous


class Comparison(Previous):
    def __init__(self,study):
        super().__init__("turn" if study in ("turn","bump") else "pair")
        self.variant = study
        if study=="pilot":
            self.roles.update(soft="pan",fast="pan",first="pan",later="pan")
        if study=="early":
            self.roles.update(soft="pan",fast="pan",soon="pan",late="pan",long="pan")
        if study=="confirm":
            self.roles.update(fast="pan",late="pan",fixed="pan",frozen="pan_frozen")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",hold="hold",
                              reset="reset",broken="pan",fixed="pan")
        if study in ("stress","varied","physics"):
            self.roles.update(frozen="pan_frozen",fixed="pan",fresh="pan")
        if study in ("verify","bump"):
            self.roles.update(frozen="pan_frozen",optical="pan",fresh="pan")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        if self.variant!="varied":
            return profiles
        if len({body.fps for body in profiles.values()})!=1:
            raise ValueError("Use --fps to vary the rendered release height")
        return {k:replace(v,delay=(.012,.040,.065)[i%3])
                for i,(k,v) in enumerate(profiles.items())}

    def vary_world(self,camera,k):
        if self.variant!="physics":
            return
        original = camera.capture
        rng = np.random.default_rng(int(camera.times[1]*1.e9)+351)
        def vary(t,world):
            camera.capture = original
            world.ball[2] = .026+rng.uniform(.135,.292)
            world.g = rng.uniform(7.,13.)
            world.bounce = rng.uniform(.55,.9)
            world.friction = rng.uniform(.05,.4)
            original(t,world)
        camera.capture = vary

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.variant!="varied":
            return
        # Widen the release error before the simulated user's guide adjustment.
        # The guide translates the center and preserves the original error.
        original = camera.capture
        rng = np.random.default_rng(int(camera.times[0]*1.e9)+350)
        shift = rng.uniform(-.055,.055)
        def vary(t,world):
            camera.capture = original
            world.ball[2] += shift
            original(t,world)
        camera.capture = vary

    def configure(self,t,k):
        Drives.configure(self,t,k)
        if t.window is None:
            return
        if k=="prior":
            t.pitch_projection = Allocation(t.window,t.follow)
            return
        gain = dict(soft=.18,fast=.85).get(k,.45)
        if self.variant in ("check","stress","varied","physics","pair","turn","verify","bump"):
            gain = .85
        if self.variant!="pilot":
            delay = dict(soon=-.033,late=.033).get(k,0.)
            fixed = k=="fixed" or (self.variant in ("verify","bump") and k!="optical")
            t.pitch_projection = Early(t.window,t.follow,t.center,lambda:t.session.last,
                                       gain,delay,.16 if k=="long" else .1,fixed=fixed)
            return
        part = k if k in ("first","later") else "all"
        t.pitch_projection = Unwind(t.window,t.follow,gain,part)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        split = t.pitch_projection
        if isinstance(split,Unwind):
            r.update(flights=split.flights,changes=split.changes)
        if isinstance(split,Early):
            r.update(changes=split.changes)


if __name__=="__main__":
    run_cli(__doc__,("pilot","early","confirm","check","stress","varied","physics","pair","turn",
                     "verify","bump"),Comparison)

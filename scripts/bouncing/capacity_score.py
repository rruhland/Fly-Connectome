"""Desk 27. Matched drive capability experiments. Simulated actuators only."""
from dataclasses import replace

from .label_score import run_cli
from .guide_score import place
from .palette_score import instrument
from .registration_score import CameraTurn


def capability(body,mode):
    """Change modeled performance, never the Sandbox motor profile."""
    if mode=="base":
        return body
    if mode in ("strong","quick","prompt","full"):
        # A hypothetical loaded shoulder, elbow and wrist able to reach
        # their commanded speed in 50 ms. Retain actual travel limits.
        speed = 70 if mode in ("quick","full") else 35
        pitch = (speed,)*3
        other = dict(lowering=pitch,down_acceleration=20*speed) if hasattr(body,"lowering") else {}
        return replace(body,speeds=(body.speeds[0],*pitch,body.speeds[4]),acceleration=20*speed,
                       lag=.5*body.lag if mode in ("prompt","full") else body.lag,**other)
    if mode not in ("rate","accel","both","lag"):
        raise ValueError("Unknown drive intervention")
    values = {}
    if mode in ("rate","both"):
        values.update(speeds=tuple(2*v for v in body.speeds))
        if hasattr(body,"lowering"):
            values.update(lowering=tuple(2*v for v in body.lowering))
    if mode in ("accel","both"):
        values.update(acceleration=2*body.acceleration)
        if hasattr(body,"lowering"):
            values.update(down_acceleration=2*body.down_acceleration)
    if mode=="lag":
        values.update(lag=.5*body.lag)
    return replace(body,**values)


class Comparison:
    def __init__(self,study):
        self.roles = dict(relative="pan")
        self.rigs = {}
        self.previous = {}
        self.mode = study

    def profiles(self,profiles):
        return {k:capability(v,self.mode) for k,v in profiles.items()}

    def placement(self,camera,k):
        rig = self.rigs[k] = CameraTurn(camera,new=True,when=10.)
        instrument(rig,"orange",True)
        place(camera,k,offsets={},heights={k:.23 if camera.body.fps==20 else .20},spread=.0325)

    def waiting(self,t,k):
        if k in self.rigs:
            self.rigs[k].attach(t)

    def configure(self,t,k):
        if t.lift_range is not None:
            if t.follow is None:
                t.follow = t.drop.player.update.__self__
            t.use_window(self.previous.get(k))

    def outcome(self,t,k,r):
        if t.window is not None and t.window.samples and k!="fresh":
            self.previous[k] = t.window.export()
        if len(self.roles)==1:
            r.update(color="orange",matched=t.frames.palette is not None and t.frames.palette.pair is not None)
            r.pop("seeing",None)


if __name__=="__main__":
    run_cli(__doc__,("base","rate","accel","both","lag","strong","quick","prompt","full"),Comparison)

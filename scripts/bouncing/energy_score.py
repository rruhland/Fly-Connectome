"""Matched desk impacts with evaluation-only surface velocity interventions."""
from dataclasses import replace
from itertools import product

import numpy as np

from .gain_score import Comparison as Previous
from .label_score import run_cli
from .plate_score import DT, collision
from .relay_score import initialize_world
from .sluggish_score import wrist_drives


MODES = ("short","prompt","wrist","elbow","shoulder","all","fast","quick")


def drive(body,mode):
    """Vary one modeled capability at a time. Do not change the bus."""
    if mode=="short":
        return body
    speeds = list(body.speeds)
    if mode in ("wrist","elbow","shoulder"):
        speeds[{"shoulder":1,"elbow":2,"wrist":3}[mode]] = 35.
    elif mode in ("all","fast","quick"):
        speeds[1:4] = [35. if mode=="all" else 70.]*3
    elif mode!="prompt":
        raise ValueError("Unknown actuator intervention")
    prompt = mode in ("prompt","quick")
    return replace(body,speeds=tuple(speeds),lag=0. if prompt else body.lag,
                   acceleration=1400. if prompt else body.acceleration)


def rise(velocity,g,drag):
    """Uninterrupted ballistic rise after one hit, using the plate integrator."""
    v = np.array(velocity,float)
    z = np.zeros(v.shape[:-1])
    for _ in range(600):
        v *= 1.-DT*drag*np.linalg.norm(v,axis=-1,keepdims=True)
        v[...,2] -= DT*g
        z += DT*np.maximum(v[...,2],0.)
        if np.all(v[...,2]<=0.):
            return z
    raise ValueError("Unresolved apex")


def audit(world,body):
    """Observe simulated impacts after advancing. No score enters the camera."""
    advance = world.advance
    records = []
    rates = np.deg2rad(body.speeds)
    if hasattr(body,"lowering"):
        rates[1:4] = np.maximum(rates[1:4],np.deg2rad(body.lowering))
    extremes = np.array(list(product((-1.,1.),repeat=5)))*rates

    def step(t,q):
        old = len(world.events)
        v,spin = world.v.copy(),world.spin.copy()
        prev,n0 = world.blade,world.normal
        advance(t,q)
        if old==len(world.events):
            return
        v *= 1.-DT*world.drag*np.linalg.norm(v)
        v[2] -= DT*world.g
        n = world.normal
        offset = world.ball-world.blade
        radial = offset-n*(offset@n)

        def surface(position,normal):
            return ((world.blade-position)+np.cross(np.cross(normal,n),radial))/DT

        def hit(u):
            return collision(v,spin,n,u,world.bounce,world.friction)[0]

        actual = surface(prev,n0)
        if not np.allclose(hit(actual),world.v,rtol=0.,atol=1.e-9):
            raise ValueError("Inconsistent replayed impulse")
        # Instant rates only. No claim that the preceding target could have
        # reached this velocity under the actual acceleration or delay.
        corners = [surface(*world.pose(q-DT*dq)) for dq in extremes]
        speeds = [actual,np.zeros(3),*corners]
        heights = 1000*rise([hit(u) for u in speeds],world.g,world.drag)
        records.append(dict(incoming=round(float(-v[2]),5),
                            outgoing=round(float(world.v[2]),5),
                            surface=round(float(actual[2]),5),
                            max_up=round(float(max(u[2] for u in speeds)),5),
                            peak=round(float(heights[0]),3),still=round(float(heights[1]),3),
                            best=round(float(max(heights)),3)))
    world.advance = step
    return records


class Comparison(Previous):
    def __init__(self,study):
        super().__init__("verify")
        self.roles = dict(relative="pan")
        self.mode = study
        self.study = "short" if study in MODES else study
        self.measures = {}

    def profiles(self,profiles):
        if self.study=="normal":
            return profiles
        fitted = wrist_drives({b.fps for b in profiles.values()})
        if self.mode in MODES:
            return {name:drive(body,self.mode) for name,body in fitted.items()}
        return fitted

    def vary_world(self,camera,k):
        def start(world):
            self.measures[k] = dict(g=world.g,drag=world.drag,bounce=world.bounce,
                                    drop=float(world.ball[2]-.026),impacts=audit(world,camera.body))
        initialize_world(camera,start)
        super().vary_world(camera,k)

    def configure(self,t,k):
        super().configure(t,k)
        # The historical gain study's prior predates the ascent cue.
        if t.window is not None and k=="prior":
            t.pitch_projection = None
            t.use_unload(rebound=True,reuse=True,ascent=True)

    def outcome(self,t,k,r):
        # Independent of the policy. Preserve public samples for blind estimation.
        super().outcome(t,k,r)
        r.update(self.measures[k])
        r["optics"] = [[round(s["stamp"]-t.active,6),
                        None if s["point"] is None else round(s["point"][2]-t.center[2],6)]
                       for s in t.samples if t.active is not None and s["stamp"]>=t.active-.4]


if __name__=="__main__":
    run_cli(__doc__,(*MODES,"trail","normal"),Comparison)

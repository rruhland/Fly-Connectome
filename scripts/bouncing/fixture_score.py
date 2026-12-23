"""Counterfactual paddle fixtures in simulation only. Controllers get no geometry."""
import numpy as np

from scripts.continual.bounce_reserve import Reserve
from scripts.continual.bounce_rim import rim_face
from .energy_score import Comparison as Drives
from .label_score import run_cli
from .lane_score import record
from .relay_score import initialize_world


PITCH = dict(relative=1.5,opposite=-1.5,mild=.75,more=2.25,steep=3.)


def fixture(world,key):
    """Vary only a modeled face. Retain center translation, inertia and actuator response."""
    if key in PITCH:
        world.mount[0] += np.deg2rad(PITCH[key])
    if key in ("level","flat"):
        world.mount[:] = 0.
    if key in ("fixed","flat"):
        world.flex = 0.
    world.blade,world.normal = world.pose(world.home)


class Comparison(Drives):
    def __init__(self,study):
        super().__init__(study)
        self.roles = dict.fromkeys(("prior","boost",*PITCH,"level","fixed","flat"),"pan")
        self.faces = dict.fromkeys(self.roles,rim_face)
        self.lanes = {}

    def vary_world(self,camera,k):
        def start(world):
            fixture(world,k)
            self.lanes[k] = record(world)
        initialize_world(camera,start)
        super().vary_world(camera,k)

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is not None and k=="boost":
            t.pitch_projection = Reserve(t.window,t.follow,t.center,lambda:t.session.last,
                                         t.marks,t.frames.wrist_times,rule="strong")

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["lane"] = self.lanes[k]
        r["boost"] = getattr(t.pitch_projection,"boost",[])
        r["adjustments"] = []


if __name__=="__main__":
    run_cli(__doc__,("normal","trail","quick","all","short"),Comparison)

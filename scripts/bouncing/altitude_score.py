"""Evaluate suggested release positions in closed loop on a fake Sandbox bus."""
from scripts.continual.bounce_guide import guide
from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .palette_score import instrument
from .registration_score import CameraTurn


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="pilot":
            self.roles.update(medium="pan",high="pan")
        self.placements = {}

    def profiles(self,profiles):
        if len({body.fps for body in profiles.values()})!=1:
            raise ValueError("Specify --fps 20 or --fps 30")
        return profiles

    def placement(self,camera,k):
        rig = self.rigs[k] = CameraTurn(camera,new=True,when=10.)
        instrument(rig,"orange",True)
        base = .23 if camera.body.fps==20 else .20
        height = dict(prior=base,medium=.23,high=.27).get(k,.25)
        capture = camera.capture
        def place(t,world):
            assert t==0.
            camera.capture = capture
            if camera.reference is not None:
                ring = guide(camera.reference,height)
                if ring is not None:
                    error = world.ball[2]-.026-.2025
                    world.ball[2] = (camera.origin[1]-ring[1])/camera.scale+error
            self.placements[k] = round(1000*(world.ball[2]-.026))
            return capture(t,world)
        camera.capture = place

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["clearance"] = self.placements[k]
        r["wrist_visible"] = sum(w is not None and s["sampled"]<.5
                                  for s,(_,_,w) in zip(t.samples,t.marks,strict=True))


if __name__=="__main__":
    run_cli(__doc__,("pilot","pair"),Comparison)

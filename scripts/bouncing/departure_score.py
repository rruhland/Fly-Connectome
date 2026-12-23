"""Desk 23. Compare first-stroke cues with a common Desk 22 motor."""
from .label_score import run_cli
from scripts.continual.bounce_departure import Departure
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_sightline import Sightline
from .guide_score import place
from .plate_score import RELEASE


def shift_wrist(camera,amount):
    """Move the top of the simulated wrist field down, preserving lost marks."""
    capture = camera.capture
    def shift(t,world):
        rows = camera.rows["arm"]
        old = rows[-1] if rows else None
        capture(t,world)
        if rows and rows[-1] is not old and rows[-1]["ball"] is not None:
            x,y,r = rows[-1]["ball"]
            rows[-1]["ball"] = [x,y-amount,r] if y-amount>r else None
    camera.capture = shift


class Comparison:
    def __init__(self,study):
        self.previous = {}
        self.study = study
        self.roles = dict(relative="pan") if study=="trace" else dict(prior="pan",relative="pan")
        self.preview = study in ("guide","confirm","repeat","shift","noise")
        self.moves = {}
        self.chosen = {}
        if study=="pilot":
            self.roles.update(lag="pan",absent="pan",both="pan")
        if study=="guide":
            self.roles.update(small="pan",large="pan")
        if study in ("confirm","shift"):
            self.roles.update(partial="pan",frozen="pan_frozen",fresh="pan")
        if study in ("shift","noise"):
            self.roles["low"] = "pan"

    def placement(self,camera,k):
        hz = camera.body.fps
        height = .23 if hz==20 else .20
        if k=="prior":
            self.moves.clear()
            self.height = height
        if self.study in ("shift","noise"):
            shift_wrist(camera,52.)
        if k=="low":
            place(camera,k,offsets={},heights={k:height-.055},spread=.0325)
            return
        correction = self.moves.get(k)
        self.chosen[k] = correction
        if correction is None:
            place(camera,k,offsets={},heights={k:height},spread=.0325)
            return
        # A new hold after a preview correction. The original placement
        # error is already represented in the last observed ball center.
        capture = camera.capture
        def start(t,world):
            assert t==0.
            camera.capture = capture
            z = (camera.origin[1]-correction[1])/camera.scale
            error = world.ball[2]-.026-.2025
            world.ball[2] = z+(.65*error if k=="partial" else 0.)
            return capture(t,world)
        camera.capture = start

    def configure(self,t,k):
        # All simulated PAN roles use the same current timing rule.
        if not self.preview and self.study!="trace" and k!="prior":
            mode = "skew" if k=="relative" else k
            t.frames.track = Departure(t.frames.track.blade,t.frames.wrist_times,mode=mode)
        if t.lift_range is not None:
            if t.follow is None:
                t.follow = t.drop.player.update.__self__
            t.use_window(self.previous.get(k))

    def outcome(self,t,k,r):
        if t.window is not None and t.window.samples and k!="fresh":
            self.previous[k] = t.window.export()
        if self.preview:
            if not hasattr(self,"height"):
                raise ValueError("Use --fps for rendered guide comparisons")
            r["adjusted"] = self.chosen.get(k) is not None
            if k=="prior" and r["acquired"]:
                blade = t.frames.track.blade
                ring = guide(blade,self.height)
                guides = {role:Sightline(ring,blade,radii=dict(small=1.75,large=3.75).get(role,2.75))
                          for role in self.roles if role not in ("prior","low")}
                for n,sample in enumerate(t.samples,1):
                    if sample["sampled"]>=RELEASE:
                        break
                    if n<len(t.samples) and t.samples[n]["sampled"]==sample["sampled"]:
                        continue
                    for role,sight in guides.items():
                        if sight.update(t.samples[:n],t.marks[:n],False):
                            self.moves[role] = sight.ring
        if k=="prior" or self.study=="trace":
            r["blade"] = t.frames.track.blade.tolist()
            r["optics"] = [[round((s["stamp"]-.5)*1000,2),round((s["sampled"]-.5)*1000,2),
                            None if w is None else round((w[0]-.5)*1000,2),*marks]
                           for s,w,marks in zip(t.samples,t.frames.wrist_times,t.marks,strict=True)
                           if s["stamp"]<=.80]


if __name__=="__main__":
    run_cli(__doc__,("trace","pair","pilot","guide","confirm","repeat","shift","noise"),Comparison)

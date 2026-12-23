"""Compare automatic hold suggestions in two rendered cameras. Fake bus only."""
from scripts.continual.bounce_color_guide import ColorGuide
from scripts.continual.bounce_guide import guide
from scripts.continual.bounce_sightline import Sightline
from .altitude_score import Comparison as Height
from .departure_score import shift_wrist
from .guide_score import place
from .label_score import run_cli
from .palette_score import COLORS, instrument
from .plate_score import RELEASE
from .registration_score import CameraTurn


class Comparison(Height):
    def __init__(self,study):
        super().__init__(study)
        self.roles = dict(scout="pan",prior="pan",relative="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold",partial="pan")
        if study=="confirm":
            self.roles.update(frozen="pan_frozen",partial="pan")
        self.index = 0

    def placement(self,camera,k):
        if k=="scout":
            self.moves = {}
            self.tone = "orange" if self.study=="orange" else tuple(COLORS)[self.index%len(COLORS)]
            self.index += 1
            self.height = .23 if camera.body.fps==20 else .20
        rig = self.rigs[k] = CameraTurn(camera,new=True,when=.235 if self.study=="confirm" else 10.)
        if self.study!="normal":
            shift_wrist(camera,52.)
        instrument(rig,self.tone,True)
        correction = self.moves.get("prior" if k=="prior" else "relative")
        if correction is None:
            place(camera,k,offsets={},heights={k:self.height},spread=.0325)
        else:
            capture = camera.capture
            def reposition(t,world):
                # Same placement error quantile if the operator partially
                # follows the new image suggestion. No true heights in Ready.
                assert t==0.
                camera.capture = capture
                error = world.ball[2]-.026-.2025
                z = (camera.origin[1]-correction[1])/camera.scale
                world.ball[2] = z+(.65*error if k=="partial" else 0.)
                return capture(t,world)
            camera.capture = reposition
        capture_height = camera.capture
        def save_height(t,world):
            camera.capture = capture_height
            capture_height(t,world)
            self.placements[k] = round(1000*(world.ball[2]-.026))
        camera.capture = save_height

    def waiting(self,t,k):
        super().waiting(t,k)
        if k!="scout" or self.rigs[k].camera.reference is None:
            return
        blade = t.frames.track.blade
        ring = guide(blade,self.height)
        t.frames.preview = ColorGuide(ring,blade)
        guides = dict(prior=Sightline(ring,blade),relative=t.frames.preview)
        cycle = t.cycle
        def step(data,deadline):
            row = cycle(data,deadline)
            if t.active is None and row["sampled"]<RELEASE:
                for role,sight in guides.items():
                    if sight.update(t.samples,t.marks,t.frames.locked(row["sampled"])):
                        self.moves[role] = sight.ring
            return row
        t.cycle = step

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r.update(color=self.tone,adjusted=k!="scout" and
                 ("prior" if k=="prior" else "relative") in self.moves)


if __name__=="__main__":
    run_cli(__doc__,("pilot","normal","orange","confirm","check"),Comparison)

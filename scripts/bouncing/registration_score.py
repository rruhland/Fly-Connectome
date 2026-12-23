"""Closed-loop table-camera turns during rendered CL694 drops. Fake bus only."""
import cv2
import numpy as np

from scripts.continual.bounce_perspective import Relight
from scripts.continual.bounce_scene import Scene
from .attempt import EndTrial
from .guide_score import place
from .label_score import run_cli
from .plate_score import RELEASE,DT
from .registration_audit import project,turn
from .scene_score import background


class CameraTurn:
    """Warp the rendered table only. The player receives estimated marks."""
    def __init__(self,camera,*,new,when,extra=0.,texture=True):
        seed = int(camera.times[0]*1.e9)
        rng = np.random.default_rng(seed+318)
        if not hasattr(camera,"render"):
            raise ValueError("Use --fps to render camera turns")
        self.start = RELEASE+when
        self.focus = rng.uniform(345.,630.)
        self.roll = rng.uniform(-4.,4.)
        self.step = np.array([rng.choice([-1.,1.])*rng.uniform(35.,65.),rng.uniform(-26.,18.)])
        self.scene = Relight() if new else Scene()
        self.errors = []
        self.missing = self.changed = self.projective = self.untracked = 0
        self.camera = camera
        # Preserve the original reference blade and render texture only
        # above the blade region on otherwise blank synthetic backgrounds.
        if texture and np.ptp(camera.background[:200,:240,0])<5.:
            camera.background[:260] = background(seed)[:260]
        reference = camera.render(camera.origin,[],camera.light,0)
        self.scene.locate(reference)
        self.generation = self.scene.generation
        self.warp = None
        capture,render = camera.capture,camera.render

        def tilted(blade,centers,light,i):
            image = render(blade,centers,light,i)
            amount = np.clip((i*DT-self.start)/.105,0.,1.)
            self.warp = turn(self.roll*amount,self.step*amount,1.,self.focus)
            if amount:
                image = cv2.warpPerspective(image,self.warp,(640,480),borderMode=cv2.BORDER_REPLICATE)
            self.frame = image
            return image
        camera.render = tilted

        def step(t,world):
            stream = camera.rows["table"]
            old = stream[-1] if stream else None
            self.warp = None
            capture(t,world)
            if not stream or stream[-1] is old or self.warp is None:
                return
            row = stream[-1]
            marks = self.scene.observe(self.frame,row["ball"],row["blade"],row.get("shape"))
            row["registered"] = marks
            row["processed"] += extra
            if t<=self.start:
                return
            matrix = marks["transform"]
            if marks["scene"]!=self.generation:
                self.changed += 1
            elif matrix is None:
                self.missing += 1
            else:
                self.untracked += int(not marks["texture"])
                self.projective += int(matrix.shape==(3,3))
                u,v = camera.origin
                points = np.array([[u,u,u],[v,v-100.,v-205.],[1.,1.,1.]])
                raw = np.vstack((project(self.warp,points),points[2]))
                error = np.linalg.norm(project(matrix,raw)-points[:2],axis=0)
                self.errors.append(round(float(error.max()),2))
        camera.capture = step

    def attach(self,t):
        t.views.scene = self.generation
        if self.camera.reference is not None:
            t.views.blade = self.camera.reference
        feed = self.camera.feed
        def snapshot(now):
            read = feed(now)
            def checked(sampled):
                data = read(sampled)
                if (data["table"] and "registered" in data["table"][-1] and
                        t.views.changed(data,waiting=t.active is None)):
                    raise EndTrial("Camera reference changed")
                return data
            return checked
        self.camera.feed = snapshot


class Comparison:
    def __init__(self,study):
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",hold="hold",reset="reset")
        if study=="cost":
            self.roles["late"] = "pan"
        self.previous = {}
        self.rigs = {}

    def placement(self,camera,k):
        when = {"waiting":-.160,"drop":0.,"still":10.}.get(self.study,.235)
        self.rigs[k] = CameraTurn(camera,new=k!="prior",when=when,texture=self.study!="sparse",
                                  extra=.003 if k=="late" else 0.)
        place(camera,k,offsets={},heights={k:.23 if camera.body.fps==20 else .20},spread=.0325)

    def waiting(self,t,k):
        self.rigs[k].attach(t)

    def configure(self,t,k):
        if t.lift_range is not None:
            if t.follow is None:
                t.follow = t.drop.player.update.__self__
            t.use_window(self.previous.get(k))

    def outcome(self,t,k,r):
        if t.window is not None and t.window.samples:
            self.previous[k] = t.window.export()
        rig = self.rigs[k]
        r.update(alignment=rig.errors,missing=rig.missing,changed=rig.changed,
                 projective=rig.projective,untracked=rig.untracked)
        # Exposure.stats compares to the unwarped silhouette. It cannot
        # score apparent ball positions after this camera movement.
        r.pop("seeing",None)


if __name__=="__main__":
    run_cli(__doc__,("waiting","drop","still","flight","sparse","check","cost"),Comparison)

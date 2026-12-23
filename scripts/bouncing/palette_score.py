"""Render both desk cameras with different ball colors. Offline simulation only."""
import cv2
import numpy as np

from scripts.continual.bounce_palette import spots
from .exposure_score import expose
from .label_score import run_cli
from .plate_score import DT,RELEASE
from .ready_views import LightTrack
from .registration_score import CameraTurn
from .guide_score import place

COLORS = dict(green=(52,223,74),white=(241,239,237),violet=(221,36,135),blue=(238,127,28))


def wrist_frame(template,color,centers,radius,light,tint,noise):
    frame = template.copy()
    if len(centers):
        expose(frame,centers,radius,color)
    lut = np.clip(np.arange(256)[:,None]*tint*light,0,255).astype(np.uint8)
    frame = cv2.LUT(frame,lut.reshape(256,1,3))
    frame = cv2.add(frame,cv2.merge([noise]*3),dtype=cv2.CV_8U)
    return cv2.GaussianBlur(frame,(5,5),1.15)


def instrument(rig,tone,enabled,extra=0.):
    cam = rig.camera
    rng = np.random.default_rng(90000+int(cam.times[1]*1.e9))
    if tone!="orange":
        cam.color = np.asarray(COLORS[tone],np.float32)
    capture = cam.capture
    tracker = LightTrack()
    template = np.full((480,640,3),(62,69,75),np.uint8)
    cv2.ellipse(template,(320,348),(104,34),3.,0,360,(21,27,170),-1)
    cv2.rectangle(template,(85,0),(163,259),(115,123,133),-1)
    tint = rng.uniform(.9,1.1,3)
    gain = rng.uniform(.65,1.1)
    noise = rng.normal(0.,3.,template.shape[:2]).astype(np.int16)

    def dual(t,world):
        table,wrist = cam.rows["table"],cam.rows["arm"]
        old = table[-1] if table else None
        previous = wrist[-1] if wrist else None
        capture(t,world)
        if cam.reference is None or world.ball[2]>1.:
            return
        if table and table[-1] is not old and enabled:
            table[-1]["spots"] = spots(rig.frame)
            table[-1]["processed"] += extra
        if wrist and wrist[-1] is not previous:
            row = wrist[-1]
            # The wrist fixture stores the shutter-averaged position. Preserve
            # independent dropout and jitter, then rasterize the full streak.
            mark = row["ball"]
            centers = []
            if mark is not None:
                history = np.array(cam.wrist)
                centers = history-history.mean(axis=0)+mark[:2]
            light = gain*(cam.change if t>=RELEASE else 1.)
            image = wrist_frame(template,cam.color,centers,27,light,tint,
                                np.roll(noise,round(t/DT)*23,axis=0))
            row["ball"] = tracker.locate(row["stamp"],image)
            if getattr(rig,"wrist_color",False):
                row["wrist_color"] = image
            # Charge for tracking raw wrist pixels even on the orange control.
            row["processed"] += .001
            if enabled:
                row["spots"] = spots(image)
                row["processed"] += extra
    cam.capture = dual


class Comparison:
    def __init__(self,study):
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",hold="hold",reset="reset")
        if study in ("cost","orange"):
            self.roles["late"] = "pan"
        self.previous = {}
        self.rigs = {}
        self.index = 0

    def placement(self,camera,k):
        if k=="prior":
            self.tone = "orange" if self.study=="orange" else tuple(COLORS)[self.index%len(COLORS)]
            self.index += 1
        when = .235 if self.study=="turn" else 10.
        rig = self.rigs[k] = CameraTurn(camera,new=True,when=when)
        instrument(rig,self.tone,k!="prior",.002 if k=="late" else 0.)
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
        r.update(color=self.tone,matched=t.frames.palette is not None and t.frames.palette.pair is not None)
        r.pop("seeing",None)


if __name__=="__main__":
    run_cli(__doc__,("pair","check","cost","orange","turn"),Comparison)

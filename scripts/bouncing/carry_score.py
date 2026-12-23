"""Evaluate table context on rendered releases using the fake bus."""
import cv2
import numpy as np

from scripts.continual.bounce_carry import coupled
from scripts.continual.bounce_rim import rim_face
from .grip_pixels import fingers, place
from .guide_score import place as guide
from .label_score import run_cli
from .palette_score import instrument
from .plate_score import DT, RELEASE
from .registration_score import CameraTurn
from .rim_score import Comparison as Rim


class Comparison(Rim):
    def __init__(self, study):
        super().__init__(study)
        self.faces = dict.fromkeys(self.roles, rim_face)
        self.style = {}

    def context_enabled(self,k):
        return k!="prior"

    def placement(self, camera, k):
        seed = int(camera.times[0]*1.e9)
        style = self.style[k] = ("still","withdraw","follow")[seed%3]
        patch = fingers(seed)
        render = camera.render
        origin = None

        def hand(blade, centers, light, i):
            nonlocal origin
            dt = i*DT-RELEASE
            if origin is None and len(centers) and dt<0:
                origin = np.mean(centers,axis=0)
            if origin is None or dt>.20:
                return render(blade, centers, light, i)
            bg = camera.background
            camera.background = bg.copy()
            offset = {"still":0., "withdraw":-.28*max(dt,0.),
                      "follow":min(.019,.2*max(0.,dt))}[style]
            place(camera.background,patch,origin+[0.,camera.scale*offset],camera.ball_r)
            try:
                return render(blade, centers, light, i)
            finally:
                camera.background = bg

        camera.render = getattr(camera,"grip_render",hand)
        rig = self.rigs[k] = CameraTurn(camera,new=True,when=.235 if self.study=="turn" else 10.)
        instrument(rig,"orange",True)
        capture = camera.capture

        def context(t,world):
            stream = camera.rows["table"]
            old = stream[-1] if stream else None
            capture(t,world)
            if stream and stream[-1] is not old and "registered" in stream[-1]:
                stream[-1]["processed"] += .0005
                if self.context_enabled(k):
                    stream[-1]["gray"] = cv2.cvtColor(rig.frame,cv2.COLOR_BGR2GRAY)
                    if getattr(rig,"edge_color",False):
                        stream[-1]["edge_color"] = rig.frame
                        stream[-1]["processed"] += getattr(rig,"edge_cost",0.)
                    if self.study!="equal":
                        stream[-1]["processed"] += .0003
        camera.capture = context
        guide(camera,k,offsets={},heights={k:.23 if camera.body.fps==20 else .20},spread=.0325)

    def waiting(self,t,k):
        if self.context_enabled(k):
            t.frames.use_carry()
        super().waiting(t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        events = t.frames.carry.events if t.frames.carry else []
        r.update(style=self.style[k],context=events,blocked=sum(map(coupled,events)))


if __name__=="__main__":
    run_cli(__doc__,("equal","check","turn"),Comparison)

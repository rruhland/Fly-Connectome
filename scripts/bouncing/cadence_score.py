"""Replay two recorded camera clocks against the same drops and wrist models."""
import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_smear import Smear
from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_relay import Relay
from .arrival_score import delay
from .camera_timing import replay, timestamps
from .exposure_score import evaluate
from .plate_score import DT, RELEASE
from .ready_views import PersistentStreak
from .relay_score import independent
from .sideways_score import Comparison as Ready
from .sluggish_score import wrist_drives
from .trace_score import Comparison as Trace

STUDIES = ("timing","boundary20","boundary30","controls20","controls30","split20","split30")


# Clock, shutter/transport regime and reduction in command delay (ms).
TIMING = dict(prior=(20,20,0),relative=(30,30,0),short=(20,30,0),long=(30,20,0),
              prompt20=(20,20,25),prompt30=(30,30,25))


def conditions(world,setup,camera,rig):
    """Evaluation only. Check the actual world after any height adjustment."""
    return np.concatenate([world.ball,world.home,world.v,world.spin,world.jac.ravel(),
                           world.mount,[world.flex,world.g,world.bounce,world.friction,world.drag],
                           setup.rotation.ravel(),setup.center,[setup.focal],rig.step,
                           [rig.roll,rig.focus,camera.light,camera.change],camera.color,
                           camera.tint,[camera.initial_tick]]).tolist()


class Comparison(Ready):
    def __init__(self,clocks,transfer,mode):
        super().__init__("pixels_grip" if transfer else "pixels")
        self.panel_name = "cadence"
        self.clocks = clocks
        self.regime = TIMING
        self.roles = dict.fromkeys(self.regime,"pan")
        self.mode_name = mode
        if mode.startswith("split"):
            hz = int(mode[-2:])
            self.regime = dict(prior=(hz,20,0),relative=(hz,30,0),shutter=(hz,30,0),
                               delivery=(hz,20,0))
            self.roles = dict.fromkeys(self.regime,"pan")
        elif mode!="timing":
            hz = int(mode[-2:])
            self.roles = dict(prior="pan",relative="pan")
            if mode.startswith("boundary"):
                self.roles.update(separate="pan",loose="pan",dual="pan")
            else:
                self.roles.update(screen="pan",separate="pan",frozen="pan_frozen",broken="pan",cold="pan_cold",
                                  fresh="pan",reset="reset",hold="hold")
            self.regime = dict.fromkeys(self.roles,(hz,hz,0))
        self.scenes = {}

    def history(self,memory,weights):
        if self.mode_name.startswith("controls"):
            return
        # Fork identical completed baseline experience for each timing intervention.
        for k in self.roles:
            memory[k] = memory["prior"]
            weights[k] = weights["prior"]
            if "prior" in self.previous:
                self.previous[k] = self.previous["prior"]
            else:
                self.previous.pop(k,None)

    def prepare(self,cam,k):
        hz,optics,saving = self.regime[k]
        # The simulation's mode tag identifies the common software stream.
        # The recorded timestamps below determine the actual frame intervals.
        phase = cam.times.copy()
        cam.initial_tick = int(np.random.default_rng(int(phase[1]*1.e9)).integers(10))
        cam.drive_saving = saving*.001
        if cam.body.lag<cam.drive_saving:
            raise ValueError("Command lag saving exceeds available lag")
        delivery = {"delivery":30,"shutter":20}.get(k,optics)
        cam.body = replace(cam.body,delay=.039 if delivery==20 else .024)
        n = round(cam.shutter*30/optics/DT)
        cam.history,cam.wrist = deque(maxlen=n),deque(maxlen=n)
        replay(cam,self.clocks[hz],table_saving=.004)
        schedule = cam.times
        # Some inherited renderers seed appearance and view turns from the
        # first shutter phase. Do not let the recorded cadence randomize them.
        cam.times = phase
        self.vary_world(cam,k)
        self.placement(cam,k)
        if self.mode_name.startswith(("boundary","controls")):
            self.rigs[k].wrist_color = True
        cam.times = schedule
        capture = cam.capture

        def record(t,w):
            capture(t,w)
            if t==0.:
                self.scenes[k] = self.conditions(w,cam,k)
        cam.capture = record

    def conditions(self,w,cam,k):
        return conditions(w,self.setups[k],cam,self.rigs[k])

    def waiting(self,t,k):
        t.idle_interval = lambda now:delay("regular",now,t.frames.processing)
        if self.mode_name.startswith(("timing","split")) or k in ("prior","hold","reset"):
            super().waiting(t,k)
        else:
            f = t.frames
            rule = k if k in ("separate","loose") else "paired"
            if k in ("dual","screen"):
                f.carry = f.track = Smear(f.track.blade,f.wrist_times,k)
            else:
                if self.mode_name.startswith("controls") and k!="separate":
                    rule = "guarded"
                f.carry = f.track = Boundary(f.track.blade,f.wrist_times,rule)
            Trace.waiting(self,t,k)
        t.drop.clock = t.relay = Relay("fit")
        if t.relay.independent:
            independent(t)

    def configure(self,t,k):
        if t.lift_range is not None and self.roles[k]=="pan":
            t.compare_lift()
        super().configure(t,k)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        cam = self.rigs[k].camera
        if self.scenes[k]!=self.scenes["prior"]:
            raise ValueError("Unmatched simulated drop")
        rows = [x for x in t.session.log if t.active is not None and x["sampled"]>=t.active]
        movement = None
        if rows:
            for x in rows:
                if rows[0]["q"][3]-x["q"][3]>=np.deg2rad(.2):
                    movement = round(1000*(x["sampled"]-RELEASE))
                    break
        r.update(scene=self.scenes[k],timing=self.regime[k],wrist_ms=movement,
                 shutter=cam.history.maxlen,lag_ms=round(1000*(cam.body.lag+.010-cam.drive_saving)),
                 delay_ms=round(1000*cam.body.delay))
        if k=="prior":
            r["trace"] = t.trace


def experiment(first,count,folder,background,transfer=False,mode="timing",*,comparison=Comparison,
               profiles=None):
    clocks = {20:timestamps(folder/("observed.jsonl" if transfer else "fall.jsonl")),
              30:timestamps(folder/"litmarks.jsonl")}
    study = comparison(clocks,transfer,mode)
    if profiles is None:
        profiles = {k.removesuffix("_30"):v for k,v in wrist_drives({30}).items()}
    result = evaluate(first,count,transfer=transfer,background=background,roles=study.roles,
                      profiles=profiles,wrist_blur=True,placement=study.prepare,
                      adjust=study.configure,waiting=study.waiting,outcome=study.outcome,
                      trackers=dict.fromkeys(study.roles,PersistentStreak),
                      faces=dict.fromkeys(study.roles,contest_face),history=study.history,
                      fixture=study.fixture)
    result.update(study=mode,recorded=True)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=STUDIES,default="timing")
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=8)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    if a.count<1:
        cli.error("Expected positive count")
    image = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    result = experiment(a.first,a.count,a.folder,image,a.transfer,a.study)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,allow_nan=False)+"\n")

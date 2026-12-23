"""Closed-loop and archived release checks on a simulated motor bus."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_dip import Dip
from scripts.continual.bounce_equilibrium import Equilibrium
from .arrival_replay import durations,prepare
from .arrival_score import delay
from .capacity_score import Comparison as Drives
from .desk_score import HOME,CL694,build,start
from .dip_audit import clips
from .label_score import run_cli
from .plate_score import RELEASE


def install(t,mode):
    track = t.frames.track = Dip(t.frames.track.blade,t.frames.wrist_times,"gap")
    if mode=="gap":
        return
    choose = t.choose
    def decide(q,ref):
        if t.active is not None and t.active==t.session.last and track.cue=="gap":
            # Only for this read. Neither an extrapolation nor a wrist
            # position is a table observation. Keep the optical log intact.
            clock = t.drop.clock
            read = clock.read
            def corrected(now,project):
                point = read(now,project)
                if point is not None and track.previous is not None and mode=="last":
                    point[2] = t.center[2]+(track.blade[1]-track.previous[2])*.020/track.radius-.026
                if (mode=="wrist" and clock.pending is not None
                        and 0<=now-clock.pending[0]<.068):
                    point = clock.pending[1].copy()
                return point
            clock.read = corrected
            try:
                return choose(q,ref)
            finally:
                clock.read = read
        return choose(q,ref)
    t.choose = decide


class Comparison(Drives):
    def __init__(self,study):
        super().__init__("base")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="mask":
            self.roles.update(last="pan",wrist="pan")
        if study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",reset="reset",hold="hold")

    def profiles(self,profiles):
        if self.study!="plain" and len({body.fps for body in profiles.values()})!=1:
            raise ValueError("Specify --fps 20 or --fps 30 to render both cameras")
        return super().profiles(profiles)

    def waiting(self,t,k):
        super().waiting(t,k)
        if k!="prior":
            install(t,k if k in ("last","wrist") else "gap")

    def placement(self,camera,k):
        super().placement(camera,k)
        if self.study=="plain":
            return
        # The table loses the moving ball during one part of the descent.
        # Preserve the raw blade, wrist data and table stamps.
        start = RELEASE+np.random.default_rng(int(camera.times[0]*1.e9)).uniform(.071,.123)
        feed = camera.feed
        def masked(now):
            read = feed(now)
            def snapshot(sampled):
                data = read(sampled)
                adjusted = []
                for r in data["table"]:
                    if start<=r["stamp"]-camera.body.delay<start+.11 and "registered" in r:
                        r = dict(r,ball=None,registered=dict(r["registered"],ball=None))
                    adjusted.append(r)
                return dict(data,table=adjusted)
            return snapshot
        camera.feed = masked


def replay(model,arm,rows,ref,reads,seed,mode):
    """No actuator feedback after release. Stop scoring at the first write."""
    rng = np.random.default_rng(seed)
    data = prepare(rows,rng)
    when = .55+rng.uniform(0.,1/30)
    block = np.roll(reads,rng.integers(len(reads)))
    now = [when-.2]
    t = start(model,arm,HOME,"pan",rows["table"][0]["fast"],ref,now)
    t.frames.use_pause()
    t.use_relay()
    t.start_stroke()
    t.pitch_weight = 0.
    t.follow_rise()
    t.use_follow_through()
    t.equilibrium = Equilibrium(translate=False,trim=True)
    t.compare_lift()
    t.use_window()
    if mode!="prior":
        install(t,mode)
    for i in range(64):
        now[0] = when+block[i%len(reads)]
        if now[0]>1.18:
            break
        snapshot = {k:[r for r in v if r["processed"]<=now[0]] for k,v in data.items()}
        row = t.cycle(snapshot,now[0]+.05)
        if row["wrote"]:
            return dict(ms=round(1000*(now[0]-1)),cue=t.frames.track.cue,
                        pitch=np.degrees(row["issued"][1:4]-t.home[1:4]).round(3).tolist())
        when += delay("regular",now[0],t.frames.processing)


def audit(folder):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    reads = durations(folder)
    for name,i,ref,data in clips(folder):
        for mode in ("prior","gap","last","wrist"):
            trials = [replay(model,arm,data,ref,reads,100*i+j,mode) for j in range(32)]
            active = [r for r in trials if r]
            lifted = [r for r in active if min(r["pitch"])<-.15]
            print(name,i,mode,len(active),len(lifted),json.dumps(active[:1]),flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:2]==["archive"]:
        cli = argparse.ArgumentParser()
        cli.add_argument("study")
        cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
        audit(cli.parse_args().folder)
    else:
        run_cli(__doc__,("mask","plain","check"),Comparison)

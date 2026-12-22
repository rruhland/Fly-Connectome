"""Rehearse Ready, missed ball, manual return, hold and restart without devices."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

from .learner import CL694
from .practice import Replay, replay, save
from .ready import Ready
from .ready_views import load_fit, save_fit
from .recall_report import Audit
from .sandbox_demo import fake


class Fixture:
    """Deterministic virtual time, one-tick motor following and recorded synthetic marks."""
    def __init__(self,f,data):
        self.f = f
        self.now = 0.
        self.stop = False
        self.reset = Event()
        self.attempts = 0
        self.start = None
        self.frames = [(s["stamp"]-data["start"],m) for s,m in
                       zip(data["samples"],data["marks"],strict=True)]
        self.rows = {"table":[],"arm":[]}
        self.home = f.holding_targets.copy()
        self.events = []
        self.last = None

    def notify(self,title,detail):
        if title!=self.last:
            self.events.append(title)
            self.last = title
        if title=="Returning":
            self.start = None
        if title=="Drop now":
            assert self.f.bus.values["Present_Position"]==self.home
            assert self.f.bus.values["Goal_Position"]==self.home
            self.attempts += 1
            self.start = self.now
            self.index = 0
            if self.attempts==3:
                self.stop = True
        if title=="Playing" and self.attempts==2 and self.now-self.start>1.4:
            self.reset.set()

    def is_set(self):
        return self.stop

    def wait(self,seconds):
        self.now += seconds
        if self.now>25:
            raise AssertionError(f"No second return {self.events}")
        values = self.f.bus.values
        values["Present_Position"] = values["Goal_Position"].copy()
        return self.stop

    def read(self):
        def append(t,marks):
            for i,rows in enumerate(self.rows.values(),1):
                rows.append(dict(stamp=t,mode="auto",fast=False,blade=marks[0],ball=marks[i]))
                del rows[:-12]
        if self.start is None or (self.attempts==1 and self.now-self.start>2):
            append(self.now,[None]*3)
        else:
            while self.index<len(self.frames):
                t,marks = self.frames[self.index]
                if self.start+t>self.now:
                    break
                append(self.start+t,marks)
                self.index += 1
        return self.rows


def run(path):
    data = json.loads(path.read_bytes())
    role = data["summary"]["role"]
    if data["summary"]["demo"] is not True or role not in ("pan","sweep"):
        raise ValueError("Use practice --demo-pan or --demo-sweep output")
    model = CL694()
    trial = Replay(model,data)
    rig = trial.views
    rig.key,rig.roll = ("auto",False),data["roll"]
    home = np.array(data["home"])
    results = []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        devices = [[1,0],[0,0]]
        save_fit(root/"survey.json",rig,devices,"fake")
        count = 0
        for restart in range(3):
            comparison = restart==2
            f,cart,settings = fake()
            cart.align(f.holding_targets,home.tolist()+[data["exchanges"][0]["ref"][5]],
                       [1]*6,verified=True)
            feed = Fixture(f,data)
            files = []
            def record(trial,reason,*,demo,root):
                with redirect_stdout(io.StringIO()):
                    files.append(save(trial,reason,demo=True,root=root))
            views = load_fit(root/"survey.json",rig.arm,devices,"fake")
            commits = []
            play = Ready(model,f,cart,settings,views,feed,feed,feed.reset,feed.notify,
                         root=root,clock=lambda:feed.now,recorder=record,
                         role=role,committed=commits.append)
            with play.checkpoints(home) as store:
                assert (store.memory.updates if store.memory else 0)==count
                play.run(home,store,comparison=comparison)
            assert len(files)==2
            assert all(f.bus.values["Torque_Enable"].values())
            for path in files:
                record = json.loads(path.read_bytes())
                stats = record["summary"]
                initial = 0 if comparison else count
                assert stats.get("starting_updates",0)==initial
                shadow = Audit(model)
                verified = replay(model,path,audit=shadow)
                metrics = shadow.result()
                assert metrics["starting_updates"]==initial
                assert metrics["total_updates"]==stats["updates"]
                if not initial:
                    errors = metrics["rms_ticks"]
                    assert errors["fresh"]==errors["saved"]==errors["blend"]
                assert verified["role"]==role and verified["updates"] in commits
                if role=="sweep":
                    assert verified["followed"]==stats["followed"]
                assert verified["optical"]==record["optical"]
                assert verified["updates"]==stats["updates"]>initial
                assert max(stats["target_span_deg"])>0
                if not comparison:
                    count = verified["updates"]
                results.append(dict(restart=restart,reason=stats["end"],cycles=verified["verified"],
                                    marks=verified["verified_marks"],updates=verified["updates"]))
            assert count==store.memory.updates
            assert len(commits)>len(files)
            if comparison:
                assert play.checkpoints(home).memory.updates==count
                assert len(list((store.path.parent/"comparison").glob("*.npz")))==2
            else:
                assert commits==sorted(set(commits)) and commits[-1]==count
            assert [r["reason"] for r in results[-2:]]==["Optical stream expired","Manual return"]
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",type=Path)
    print(json.dumps(run(parser.parse_args().log),indent=2))

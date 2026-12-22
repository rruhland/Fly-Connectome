"""Time the single-drop software using synthetic aligned marks and Sandbox FakeBus."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .learner import CL694
from .practice import Replay, one, replay, save
from .sandbox_demo import fake


class TimedMarks:
    """Expose saved, already synchronized simulated marks at their relative times."""
    def __init__(self, data):
        self.schedule = []
        for sample,marks in zip(data["samples"],data["marks"],strict=True):
            self.schedule.append((sample["stamp"]-data["start"],marks))
        # A blank pretrial frame makes the feed available before exposure one.
        self.start = time.perf_counter()
        self.rows = {name:[dict(stamp=self.start,mode="auto",fast=False,blade=None,ball=None)]
                     for name in ("table","arm")}

    def read(self):
        now = time.perf_counter()
        while self.schedule and self.start+self.schedule[0][0]+.018 <= now:
            t,marks = self.schedule.pop(0)
            for i,rows in enumerate(self.rows.values(),1):
                rows.append(dict(stamp=self.start+t,mode="auto",fast=False,
                                 blade=marks[0],ball=marks[i]))
                del rows[:-12]
        return self.rows


def run(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if data["version"]!=2 or data["summary"]["demo"] is not True:
        raise ValueError("Use the synthetic v2 log produced by practice --demo")
    model = CL694()
    replay(model,path)
    trial = Replay(model,data)
    rig = trial.views
    rig.key = ("auto",False)
    rig.roll = data["roll"]
    f,cart,settings = fake()
    cart.align(f.holding_targets, data["home"]+[data["exchanges"][0]["ref"][5]],
               [1]*6,verified=True)
    with TemporaryDirectory() as folder:
        files = []
        def synthetic(current, reason, *, demo):
            files.append(save(current,reason,demo=True,root=Path(folder)))
        print("Simulation only. In-memory Sandbox bus.",flush=True)
        one(model,f,cart,settings,rig,TimedMarks(data),trial.drop.role,recorder=synthetic)
        result = replay(model,files[0])
        output = json.loads(files[0].read_text())
        elapsed = [1000*(r["ack"]-r["start"]) for r in output["exchanges"]]
        result["software_ms_p50_p95_max"] = np.percentile(elapsed,[50,95,100]).round(3).tolist()
        result["simulated_hold"] = (all(f.bus.values["Torque_Enable"].values())
                                    and f.bus.values["Present_Position"]==f.bus.values["Goal_Position"])
        return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_log",type=Path)
    print(json.dumps(run(parser.parse_args().demo_log),indent=2))

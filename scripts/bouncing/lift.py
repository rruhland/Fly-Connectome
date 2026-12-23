"""One attended lift measurement on an already held arm. No arming or release."""
import json
from pathlib import Path
import time

import numpy as np

from scripts.continual.bounce_motion import motion_report
from .bridge import JOINTS
from .encounter import Observer
from .sandbox_stream import drive_profile

START,RETURN,END = 9,24,42


class Lift(Observer):
    def __init__(self,home,arm,limits):
        super().__init__(np.full(5,np.deg2rad(2.5)))
        self.home = np.asarray(home,float).copy()
        self.target = self.home.copy()
        low,high = np.asarray(limits,float)[:5].T
        if not np.all((self.home>=low)&(self.home<=high)):
            raise ValueError("Drop pose outside joint range")
        self.target[1:4] = np.maximum(low[1:4],self.home[1:4]-np.deg2rad(1.75))
        if not np.all((self.target>=low)&(self.target<=high)):
            raise ValueError("Lift outside joint range")
        delta = np.diff(arm.pose([self.home,self.target])[:,:3],axis=0)[0]
        if not (delta[2]>.005 and np.linalg.norm(delta)<.035):
            raise ValueError("Choose a level pose with room to lift")
        self.index = 0

    def choose(self,q,ref):
        dest = self.target if START<=self.index<RETURN else self.home
        self.index += 1
        return (dest-ref)/self.stride


def test_lift(controller,arm,*,root=Path("runs/ready/lifts")):
    """Use the practice clock and stream, recording only numeric camera marks."""
    session = controller.session()
    owner = session.follower
    if set(owner.owned)!=set(JOINTS):
        raise RuntimeError("Hold the arm before a lift")
    home = np.array(session.cart.q_from_raw(owner.holding_targets)[:5])
    lift = Lift(home,arm,session.cart.context()["joint_limits"])
    rows,loads = [],[]
    record = dict(version=1,home=home.tolist(),active=None,exchanges=session.log,
                  return_at=None,table=rows,loads=loads,acceleration_raw=session.settings.acceleration,
                  drive=drive_profile(session),speed_deg_s=session.settings.speed_degrees,complete=False)
    try:
        for i,(data,deadline) in enumerate(controller.windows()):
            for mark in data["table"]:
                if not rows or mark["stamp"]>rows[-1]["stamp"]:
                    point = mark["blade"]
                    rows.append(dict(stamp=mark["stamp"],blade=None if point is None else
                                     np.asarray(point,float).tolist()))
            if controller.stop.is_set():
                break
            row = session.cycle(lift,lift.choose,deadline=deadline)
            if i==START:
                record["active"] = row["sampled"]
            if i==RETURN:
                record["return_at"] = row["sampled"]
            if i==0:
                record["caps"] = [owner.applied_output_caps[k] for k in JOINTS]
            if session.clock()-row["start"]<.023:
                load = owner.read("Present_Load")
                loads.append(dict(stamp=session.clock(),raw=[load[k] for k in JOINTS]))
            if i==END-1:
                record["complete"] = True
                break
    finally:
        session.hold()
        root = Path(root)
        root.mkdir(exist_ok=True,parents=True)
        path = root/f"{time.time_ns()}.json"
        record["motion"] = motion_report(record,arm)
        with path.open("x",encoding="utf8") as out:
            json.dump(record,out,allow_nan=False)
    return record

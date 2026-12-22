"""Attended measurement of the current arm and blade. No startup motion."""
import argparse
from contextlib import suppress
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

import numpy as np

from scripts.continual.bounce_issued import Issued
from .bridge import BOUNCE_ACCELERATION, JOINTS
from .control_score import build
from .learner import CL694
from .location import ORIGIN
from .sandbox_demo import SANDBOX, fake
from .sandbox_stream import Session


def tracks():
    root = ORIGIN
    request = Request(root+"/recent", data=b"{}", headers={
        "Content-Type":"application/json","Origin":root})
    with urlopen(request,timeout=2) as response:
        return json.load(response)


def profile():
    sys.path.insert(0,str(SANDBOX))
    from cartesian_path import CartesianPath
    from follower_bridge import load_calibration
    from follower_preview import MotionSettings
    state = SANDBOX.parent/"state"
    home = state/".cache/huggingface/lerobot"
    name = "SO-101-Arm.json"
    config = json.loads((home/"robots"/name).read_text(encoding="utf-8-sig"))
    cal = load_calibration(home/"calibration/robots/so_follower"/name)
    cart = CartesianPath(cal,clock=time.monotonic,profile_path=state/"cartesian"/name)
    if not cart.profile:
        raise ValueError("Expected the verified Sandbox alignment for this follower")
    settings = MotionSettings(gripper_contact=True,acceleration=BOUNCE_ACCELERATION)
    settings.validate()
    return config["follower_port"],cal,cart,settings


def correspondences(rows,frames):
    """Match by host acquisition times. Exclude gaps and extrapolation."""
    if len(rows)<2:
        return []
    times = np.array([r["sampled"] for r in rows])
    if np.any(np.diff(times)<=0):
        raise ValueError("Expected increasing encoder sample times")
    data = []
    for frame in frames:
        t = frame["stamp"]
        k = int(times.searchsorted(t))
        if not frame.get("blade") or k == len(rows):
            continue
        if times[k] == t:
            data.append((t,np.array(rows[k]["q"][:5]),frame["blade"]))
            continue
        if not k:
            continue
        interval = times[k]-times[k-1]
        if not 0 < interval < .075:
            continue
        weight = (t-times[k-1])/interval
        q = (1-weight)*np.array(rows[k-1]["q"])+weight*np.array(rows[k]["q"])
        data.append((t,q[:5],frame["blade"]))
    return data


def analyze(data, history=()):
    rows = data["exchanges"]
    result = dict(exchanges=len(rows),demo=data["demo"])
    if "profile" in data:
        result["profile"] = data["profile"]
    if "failure" in data:
        result["failure"] = data["failure"]
    if not rows:
        return result
    result["motion_deg"] = np.rad2deg(np.ptp([r["q"] for r in rows],axis=0)).round(3).tolist()
    result["cycle_ms_p50_p95"] = np.round(1000*np.percentile(
        [r["ack"]-r["start"] for r in rows],[50,95]),2).tolist()
    if "axis" in data:
        from scripts.continual.bounce_body_score import drop, table
        from scripts.continual.bounce_probe import score, seeded
        from scripts.continual.bounce_response import kinematics, match
        earlier = (drop(Path(f"artifacts/cl694_encounter_repeat/reset-{i}.json.gz"))
                   for i in (0,1))
        result["response"] = score(data, seeded(table(),earlier), history)
        if not data["demo"]:
            result["reversal"] = match(data)
            result["measured"] = kinematics(rows, JOINTS.index(data["axis"]))
    for camera,frames in data["frames"].items():
        matched = correspondences(rows,frames)
        summary = dict(pairs=len(matched))
        if len(matched)>=10 and not data["demo"]:
            _,angles,xy = zip(*matched)
            q,p = np.array(angles),np.array(xy)
            n = int(.7*len(q))
            x,y = q-q[:n].mean(0),p-p[:n].mean(0)
            a = x[:n]
            # Ridge around zero motion. Underexcited directions stay uncertain.
            coef = np.linalg.solve(a.T@a+.005**2*np.eye(5),a.T@y[:n])
            summary.update(px_per_rad=coef.round(3).tolist(),
                rank=int(np.linalg.matrix_rank(a,tol=.01)),
                test_pixels=round(float(np.linalg.norm(y[n:]-x[n:]@coef,axis=1).mean()),3),
                still_pixels=round(float(np.linalg.norm(y[n:],axis=1).mean()),3))
        result[camera] = summary
    return result


class Excite:
    """Direct joint increments with feedback, no stored trajectory."""
    def __init__(self, axis, initial, limits):
        self.i = axis
        self.origin = float(initial[axis])
        self.bound = min(.04,self.origin-limits[axis][0],limits[axis][1]-self.origin)
        if self.bound < .012:
            raise ValueError("Choose a joint with room for a bidirectional experiment")
        self.sign = 1.

    def __call__(self, q, ref):
        position = ref[self.i]-self.origin
        if self.sign*position >= .85*self.bound:
            self.sign *= -1
        step = np.zeros(5)
        step[self.i] = np.clip(.004*self.sign,-self.bound-position,self.bound-position)
        return step/(5.2/60)


def record(model, follower, cart, settings, axis, *, demo, root=Path("runs/identification")):
    q = np.array(cart.q_from_raw(follower.holding_targets))
    _,goal = build(model,q[:5],"goal")
    learner = Issued(goal.player)
    probe = Excite(axis,q,cart.context()["joint_limits"])
    session = Session(follower,cart,settings)
    data = dict(version=1,demo=demo,axis=JOINTS[axis],exchanges=session.log,frames={})
    if settings is not None:
        data["profile"] = dict(speed_deg_s=settings.speed_degrees,
                               requested_acceleration_raw=settings.acceleration)
        for field in ("Maximum_Acceleration","Acceleration_Multiplier"):
            values = follower.motor_configuration.get(field,{})
            if JOINTS[axis] in values:
                data["profile"][field] = values[JOINTS[axis]]
    root.mkdir(parents=True,exist_ok=True)
    path = root/f"{time.time_ns()}.json"
    try:
        if not demo:
            tracks()
        start = time.perf_counter()
        for i in range(72):
            due = start+i/30
            time.sleep(max(0.,due-time.perf_counter()))
            session.cycle(learner,probe,deadline=due+1/30)
    except BaseException as exc:
        data["failure"] = type(exc).__name__
        raise
    finally:
        try:
            session.hold()
            if session.log and "profile" in data and "failure" not in data:
                # One observation after hold, outside the control timing window.
                # A readback mismatch is evidence for the operator, never a release.
                with suppress(OSError, RuntimeError, ValueError, TypeError):
                    values = follower.read("Acceleration")
                    data["profile"]["after_hold_acceleration_raw"] = {
                        j: int(values[j]) for j in JOINTS if j in values}
        finally:
            # Keep partial evidence on abort. A demo never pairs artificial q
            # with the real camera stream.
            if not demo:
                with suppress(OSError,ValueError):
                    data["frames"] = tracks()
            data["updates"] = learner.model.n
            with path.open("x",encoding="utf8") as out:
                json.dump(data,out,allow_nan=False)
            print("Saved",path,flush=True)
    print(json.dumps(analyze(data),indent=2))


def attended(model, port, cal, cart, settings, *, operator=None):
    if not sys.stdin.isatty():
        raise RuntimeError("Needs the local operator terminal")
    from follower_preview import PreviewFollower
    from sts_motion_bus import open_profile_bus
    print("Use only with the LeLab preview disconnected. One bus owner at a time.")
    if input(f"Read {port} from the Sandbox follower profile? Type READ > ")!="READ":
        return
    bus = open_profile_bus(port,cal)
    try:
        follower = PreviewFollower(bus,cal,clock=time.monotonic)
        actual = follower.holding_status(follower.check_connection())
        print("Measured degrees",np.rad2deg(cart.q_from_raw(actual)).round(1))
        print("Use a supported arm, clamped base, clear paddle and reachable power cutoff.")
        if operator is not None:
            return operator(model,follower,cart,settings)
        if input("Hold all six joints at the measured pose? Type HOLD > ")!="HOLD":
            return
        follower.arm(JOINTS)
        print("Holding. Type a joint name for a 2.4 s experiment within ±2.3° of its starting target.")
        print(*JOINTS[:5])
        while True:
            try:
                choice = input("Joint, or RELEASE SUPPORTED to turn torque off > ").strip()
                if choice=="RELEASE SUPPORTED":
                    follower.release()
                    return
                if choice in JOINTS[:5]:
                    record(model,follower,cart,settings,JOINTS.index(choice),demo=False)
            except KeyboardInterrupt:
                follower.pause()
                print("Holding. No automatic resume.")
            except EOFError:
                follower.pause()
                print("Operator terminal closed. Requested hold without torque release.")
                return
            except Exception as exc:
                print("Experiment ended.",exc)
                follower.pause()
    finally:
        bus.disconnect(disable_torque=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo",action="store_true")
    group.add_argument("--attended",action="store_true")
    group.add_argument("--analyze",type=Path)
    parser.add_argument("--history",type=Path,nargs="+",
                        help="Earlier original timestamped logs for offline replay, oldest first")
    args = parser.parse_args()
    if args.history and not args.analyze:
        parser.error("--history requires --analyze")
    if args.analyze:
        paths = [*(args.history or []), args.analyze]
        if args.history:
            if not all(p.stem.isdecimal() for p in paths) or any(
                    int(a.stem) >= int(b.stem) for a,b in zip(paths,paths[1:])):
                parser.error("Use original timestamped filenames, earliest to latest")
        *history, data = [json.loads(path.read_text(encoding="utf8")) for path in paths]
        print(json.dumps(analyze(data, history),indent=2))
        return
    model = CL694()
    if args.demo:
        record(model,*fake(),3,demo=True)
        return
    port,cal,cart,settings = profile()
    print(f"Probe profile {settings.speed_degrees:g} deg/s, acceleration {settings.acceleration} raw.")
    if args.attended:
        attended(model,port,cal,cart,settings)
        return
    print("CL694 and saved Sandbox alignment loaded. No port opened.")
    for name,frames in tracks().items():
        print(name,len(frames),"frames,",sum(bool(r.get("blade")) for r in frames),"blade detections")


if __name__=="__main__":
    main()

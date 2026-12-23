"""Compare pitch damping with logged 100 degree/s drives and fixed encoder feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_equilibrium import Equilibrium
from scripts.continual.bounce_lift_range import FixedRange,follow_through


UNIT = 2*np.pi/4095
PITCH = slice(1,4)


def integrate(rows,holds,limits,vertical,damping,home,room):
    """Round each candidate to servo counts. Feed its own rounded offset forward."""
    start = np.asarray(rows[0]["ref"][:5])
    q0 = np.asarray(rows[0]["q"][PITCH])
    offset = np.zeros(3)
    radius = np.deg2rad(8.)
    lo = np.maximum(-radius,limits[PITCH,0]-start[PITCH])
    hi = np.minimum(radius,limits[PITCH,1]-start[PITCH])
    targets = []
    for row in rows:
        step = np.subtract(row["issued"][PITCH],row["ref"][PITCH])
        measured = np.asarray(row["q"][PITCH])-q0
        if row["sampled"] in holds:
            if np.any(abs(step)>1.e-8):
                raise ValueError("Nonzero pitch command in optical hold")
            damping.previous = offset.copy()
        else:
            # The original return increment can exceed the remaining room
            # because the replayed lift is smaller. Apply the existing cap
            # from the new reference before passing it through damping.
            ref = start.copy()
            ref[PITCH] += offset
            step = follow_through(np.r_[0.,step,0.],ref-home,np.ones(5),room)[PITCH]
            step = np.clip(step,lo-offset,hi-offset)
            step = damping.apply(step,offset.copy(),measured,vertical)
            if np.shape(step)!=(3,) or not np.isfinite(step).all():
                raise ValueError("Invalid filtered pitch")
            offset = UNIT*np.rint(np.clip(offset+step,lo,hi)/UNIT)
        target = np.array(row["issued"][:5])
        target[PITCH] = start[PITCH]+offset
        targets.append(target)
    return np.asarray(targets)


def describe(arm,initial,positions,times):
    """Relative blade height and normal angle from SO-101 forward kinematics."""
    origin = arm.pose(initial)[0]
    poses = np.asarray([arm.pose(q)[0] for q in positions])
    z = (poses[:,2]-origin[2])*1000
    angle = np.degrees(np.arccos(np.clip(poses[:,3:]@origin[3:],-1.,1.)))
    delta = np.degrees(np.diff(np.vstack((initial,positions)),axis=0)[:,PITCH])
    changes = np.diff(delta,axis=0)
    return dict(peak_mm=round(float(max(z)),2),peak_ms=round(1000*float(times[np.argmax(z)])),
                end_mm=round(float(z[-1]),2),max_tilt_deg=round(float(max(angle)),2),
                max_step_change_deg=round(float(np.max(abs(changes),initial=0.)),3),
                step_change_rms_deg=round(float(np.sqrt(np.mean(changes**2))),3) if len(changes) else 0.,
                absolute_travel_deg=round(float(abs(delta).sum()),2))


def compare(data,arm,vertical,damping):
    active = data["active"]
    rows = [r for r in data["exchanges"] if r["sampled"]>=active]
    if not rows:
        return None
    holds = set(data.get("wrist_relay",{}).get("holds",[]))
    initial = np.array(rows[0]["ref"][:5])
    times = np.array([r["sampled"]-active for r in rows])
    goals = np.array([r["issued"][:5] for r in rows])
    actual = np.array([r["q"][:5] for r in rows])
    feedback_times = times
    terminal = data.get("terminal_feedback")
    if terminal and terminal["sampled"]>rows[-1]["sampled"]:
        feedback_times = np.r_[times,terminal["sampled"]-active]
        actual = np.vstack((actual,terminal["q"][:5]))
    room = FixedRange().observe(actual[0])
    if "equilibrium" in data:
        recorded = data["equilibrium"]
        eq = Equilibrium(translate=recorded["translate"],trim=recorded["trim"])
        eq.offset = np.asarray(recorded["offset"])
        room = eq.room(room)
    filtered = integrate(rows,holds,np.asarray(data["limits"]),vertical,damping,
                         np.asarray(data["home"]),room)
    changed = np.max(abs(filtered-goals),axis=1)>1.e-8
    return dict(profile=data["wrist_relay"]["profile"],samples=len(rows),holds=len(holds),
                opening_unchanged=not changed[0],changed_goals=int(changed.sum()),
                original=describe(arm,initial,goals,times),
                damped=describe(arm,initial,filtered,times),
                encoders=describe(arm,actual[0],actual,feedback_times))


def unload_comparison(model,data):
    """Apply only the recovery correction to the original acknowledged tape.

    Keep the optical tape and encoder evidence fixed, round new references
    to counts and integrate them separately. No simulated ball state.
    """
    from .practice import replay_record
    from scripts.continual.bounce_rise_drive import Unload
    recovery = Unload()
    active = data["active"]
    holds = set(data["wrist_relay"]["holds"])
    rows = {r["sampled"]:r for r in data["exchanges"] if r["sampled"]>=active}
    if not rows:
        return None
    original,filtered = [],[]
    previous = 0
    baseline = None
    offset = np.zeros(5)
    def collect(trial):
        nonlocal previous,baseline,offset
        now = trial.session.last
        begin,previous = previous,len(trial.samples)
        if now not in rows:
            return
        arm = trial.drop.player.arm
        if baseline is None:
            baseline = arm.pose(trial.home)[0,2]
        track = trial.frames.track
        for s,marks in zip(trial.samples[begin:],trial.marks[begin:],strict=True):
            recovery.observe(s["stamp"],marks,track.radius,track.blade[2])
        row = rows[now]
        issued = np.asarray(row["issued"][:5])
        if now not in holds:
            # replay_record calls audit before the response window observes q.
            origin = next(iter(rows.values()))["q"]
            measured = np.subtract(row["q"][1:4],origin[1:4])
            unwind = recovery.apply(now,active,offset,measured,trial.window.vertical)
            step = issued-row["ref"][:5] if unwind is None else unwind
            bounds = trial.limits-trial.home[:,None]
            limit = np.radians(8.)
            offset = UNIT*np.rint(np.clip(offset+step,np.maximum(-limit,bounds[:,0]),
                                          np.minimum(limit,bounds[:,1]))/UNIT)
        original.append(1000*(arm.pose(issued)[0,2]-baseline))
        filtered.append(1000*(arm.pose(trial.home+offset)[0,2]-baseline))
    replay_record(model,data,audit=collect)
    return dict(unload_ms=[round(1000*(t-active)) for t in recovery.changes],
                opening_unchanged=bool(abs(original[0]-filtered[0])<1.e-6),
                end_mm=[round(float(v[-1]),1) for v in (original,filtered)],
                peak_mm=[round(float(max(v)),1) for v in (original,filtered)])


def audit(folder,*,unload=False):
    from .practice import CL694,Replay
    from scripts.continual.bounce_damping import Damping
    model = CL694()
    results = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if unload:
            if (data.get("wrist_relay",{}).get("profile")=="react1"
                    and data.get("clearance")!="rise2" and data.get("active") is not None
                    and not data["summary"].get("demo") and data.get("response_window")):
                results[path.name] = unload_comparison(model,data)
            continue
        if ("damping" in data or data.get("speed_deg_s")!=100 or data.get("active") is None or
                data["summary"].get("demo") or not data.get("response_window")):
            continue
        trial = Replay(model,data)
        result = compare(data,trial.drop.player.arm,trial.window.vertical,Damping())
        if result is not None:
            results[path.name] = result
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unload",action="store_true",help="Apply raised-paddle feedback to prior Reactive logs")
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,unload=args.unload),indent=2,allow_nan=False))

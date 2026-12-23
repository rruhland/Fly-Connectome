"""Offline comparison of CL694 command cadence with recorded feedback held fixed."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_flow import Flow
from scripts.continual.bounce_travel import Travel

UNIT = 360/4095


def rounded(step):
    return UNIT*np.rint(step/UNIT)


def cadence(delta):
    """Absolute angular variation of a command tape, not measured acceleration."""
    peak = np.max(abs(np.diff(delta[:,1:4],axis=0)),initial=0.)
    travel = abs(delta).sum(axis=0)
    return dict(n=len(delta),repeats=int((abs(delta)<1.e-6).all(axis=1).sum()),
                max_pitch_step_change_deg=round(float(peak),3),
                travel_deg=travel.round(3).tolist())


def shadow(trial,data,*,flow,freeze=False,check=True):
    """Run the controller on a fixed tape of marks, commands and responses."""
    active = data["active"]
    held = set(data["wrist_relay"].get("holds",[]))
    trial.flow = Flow() if flow else None
    if freeze:
        # Keep the same pre-drop motor, including evidence carried across
        # releases. Record normal responses but freeze the actual readout.
        model = trial.drop.learner.model
        bank = [model.coefficient(i+1) for i in range(len(model.gram))]
        model.coefficient = lambda h: bank[h-1].copy()
    candidate = []
    cold = 0
    for i,row in enumerate(data["exchanges"]):
        now = trial.session.last = row["sampled"]
        if "verified_gap" in row:
            trial.resume_verified(row)
        q = np.asarray(row["q"][:5])
        ref = np.asarray(row["ref"][:5])
        trial.observe(2*i,q,ref)
        request = trial.choose(q,ref)
        if now>=active:
            if check and (now==active or now in held):
                if not np.allclose(row["request"],request,atol=1.e-8,rtol=0.):
                    raise ValueError("Opening or optical hold changed")
            candidate.append(rounded(np.degrees(request*trial.stride)))
            player = trial.drop.player
            if now not in held and player.deadline is not None and player.tick>=player.deadline+4:
                cold += 1
        trial.acknowledge(np.asarray(row["issued"][:5]))
    return np.asarray(candidate),cold


def compare(model,data,*,controls=False):
    """Same measured poses, references, marks, online updates and release in both passes.

    Only the inverse extension switches. Never treat changed proposals as real
    responses. Compare both command streams in degrees after servo rounding.
    """
    from .practice import Replay
    active = data["active"]
    rows = [r for r in data["exchanges"] if r["sampled"]>=active]
    if not rows:
        return None
    held = set(data["wrist_relay"].get("holds",[]))
    keep = np.asarray([r["sampled"] not in held for r in rows])
    observed = np.degrees([np.subtract(r["issued"][:5],r["ref"][:5]) for r in rows])
    encoders = np.degrees([r["q"][:5] for r in rows])
    trial = Replay(model,data)
    if trial.window is None:
        return None
    enabled = trial.flow is not None
    other,cold = shadow(trial,data,flow=not enabled)
    base,flow = (other,observed) if enabled else (observed,other)
    changed = (abs(base-flow)>1.e-5).any(axis=1)
    summary = dict(acknowledged=cadence(observed[keep]),baseline=cadence(base[keep]),
                   flow=cadence(flow[keep]),holds=len(rows)-int(keep.sum()),expired=cold,
                   nonzero_requests_rounded_away=int(sum(
                       valid and np.any(row["request"]) and max(abs(delta))<1.e-6
                       for row,delta,valid in zip(rows,observed,keep))),
                   encoder_span_deg=np.ptp(encoders,axis=0).round(3).tolist(),
                   changed_ms=[round((r["sampled"]-active)*1000)
                               for r,c in zip(rows,changed) if c])
    if controls:
        frozen,_ = shadow(Replay(model,data),data,flow=True,freeze=True)
        fresh = dict(data,initial_memory=None)
        donor,_ = shadow(Replay(model,fresh),fresh,flow=True,freeze=True,check=False)
        for label,delta in (("frozen_start",frozen),("frozen_table",donor)):
            altered = (abs(delta-flow)>1.e-5).any(axis=1)
            summary[label] = dict(**cadence(delta[keep]),changed=int(altered.sum()),
                                  first_ms=next((round((r["sampled"]-active)*1000)
                                                 for r,c in zip(rows,altered) if c),None))
        # The height ablation removes Unload, a prerequisite of restart.
        if trial.reactive and trial.window is not None and not any("verified_gap" in r for r in rows):
            # Same measured feedback, motor memory, damping and clipping in
            # both arms. A changed request cannot establish a higher rebound.
            matched = []
            for enable in (False,True):
                other = Replay(model,data)
                if other.damping is None:
                    other.use_damping()
                other.rise_drive = None
                other.unstick = None
                if enable:
                    other.use_rise_drive()
                tape,_ = shadow(other,data,flow=True)
                matched.append(tape)
            difference = matched[1]-matched[0]
            summary["height_feedback"] = dict(events=other.rise_drive.events,
                changed_pitch=[[round((row["sampled"]-active)*1000),*delta[1:4].round(3).tolist()]
                               for row,delta in zip(rows,difference) if np.any(delta[1:4])])
    if data["summary"].get("unload_ms") is not None:
        times = np.asarray([r["sampled"]-active for r in rows])
        index = int(np.searchsorted(times,data["summary"]["unload_ms"]/1000))
        if 1<index<len(times) and keep[index] and min(observed[index-1,1:4])<-.1:
            summary["unload"] = brake(observed[:,1:4],encoders[:,1:4],trial.window.vertical,index)
    return summary


def paths(goals):
    """Thirty Hz from rest. Include the faster drives as alternative hypotheses."""
    bank = Travel()
    grid = np.meshgrid([2,4,5,6,7,8],[8,16,22,34,50,70,100],
                       [180,600,950,1600,2600],[.08,.28,.6],indexing="ij")
    bank.delay,bank.speed,bank.accel,bank.slack = [x.reshape(-1,1) for x in grid]
    q = np.zeros((len(bank.speed),3))
    v,queue = q.copy(),bank.queue
    poses = [q]
    for target in goals:
        q,v,queue = bank.step(q,v,queue,target)
        poses.append(q)
    return np.asarray(poses)


def brake(step,measured,vertical,index):
    """Fit on the logged path. Vary one target while preserving later goals.

    Restrict the counterfactual to a known reversal. The hold control keeps
    the earlier goal for the remainder of the 267 ms analysis. The offline
    comparison cannot establish contact, learner gains or future feedback.
    """
    goal = np.cumsum(step[:8],axis=0)
    goal = np.pad(goal,((0,8-len(goal)),(0,0)),mode="edge")
    if not 1<index<len(goal):
        return None
    q = measured[:8]-measured[0]
    cost = abs(paths(goal)[:len(q)]-q[:,None,:]).mean(axis=0)
    weights = np.exp(-(cost-cost.min(axis=0))/.045)
    weights /= weights.sum(axis=0)
    def metrics(target):
        lift = np.sum(paths(target)*weights,axis=1)@np.radians(vertical)*1000
        peak = np.argmax(lift)
        variation = np.max(abs(np.diff(target,n=2,axis=0)))
        return dict(max_step_change_deg=round(float(variation),3),
                    peak_mm=round(float(lift[peak]),1),peak_ms=round(peak*1000/30),
                    peak_mm_s=round(float(np.diff(lift).max()*30)),
                    final_mm=round(float(lift[-1]),1))
    early = goal.copy()
    early[index-1] = goal[index-2]+rounded(np.maximum(step[index-1],.75*step[index-1]))
    later = goal.copy()
    later[index] = goal[index-1]+.5*step[index]
    hold = goal.copy()
    hold[index:] = goal[index-1]
    return dict(fitted_mae_deg=(cost*weights).sum(axis=0).round(3).tolist(),
                observed_goals=metrics(goal),trim_last_lift=metrics(early),
                half_return=metrics(later),omit_return=metrics(hold))


def audit(folder,detail=False,controls=False):
    from .practice import CL694
    model = CL694()
    logs = {}
    groups = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if (not data.get("wrist_relay") or data["summary"].get("demo")
                or data.get("active") is None):
            continue
        result = compare(model,data,controls=controls)
        if result is None:
            continue
        key = f'{data["speed_deg_s"]}/{data["wrist_relay"]["profile"]}/{data.get("strong_wrist")}'
        if data.get("damping")=="glide1":
            key += "/glide1"
        group = groups.setdefault(key,dict(drops=0,exchanges=0,holds=0,expired=0,rounded_away=0,
                                           repeats_off=0,repeats_on=0,changed=0))
        group["drops"] += 1
        group["exchanges"] += result["baseline"]["n"]
        group["holds"] += result["holds"]
        group["expired"] += result["expired"]
        group["rounded_away"] += result["nonzero_requests_rounded_away"]
        group["repeats_off"] += result["baseline"]["repeats"]
        group["repeats_on"] += result["flow"]["repeats"]
        group["changed"] += len(result["changed_ms"])
        if controls:
            for label in ("frozen_start","frozen_table"):
                group[label] = group.get(label,0)+result[label]["changed"]
        if detail:
            logs[path.name] = result
        elif result.get("unload"):
            logs[path.name] = result["unload"]
    # The archived simulation commands use the same 30 Hz bus. Skip the two
    # empty startup slots. This reference has different physics and duration.
    return dict(archive_reset0=cadence(np.asarray(model.example[2:])),groups=groups,logs=logs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--controls",action="store_true",
                        help="Count changed commands against frozen initial and table motors")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,args.detail,args.controls),indent=2))

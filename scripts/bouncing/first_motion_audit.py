"""Offline first action readout, with the real response and matched servo hypotheses."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_first_motion import FirstMotion
from .flow_audit import paths,rounded


def onset(t,travel,threshold=.25):
    """First of two readings confirming lift by one and the same axis."""
    for i in range(1,len(t)-1):
        if np.any(np.maximum(travel[i],travel[i+1])<=-threshold):
            return round(1000*float(t[i]))
    return None


def fit(records):
    # Match independent hypotheses of the first five intervals at each axis.
    errors = []
    for record in records:
        measured = record["measured"]
        pred = paths(record["step"].cumsum(axis=0))
        errors.append(abs(measured[:,None,:]-pred).mean(axis=0))
    cost = np.mean(errors,axis=0)
    weights = np.exp(-(cost-cost.min(axis=0))/.012)
    return weights/weights.sum(axis=0)


def opening(trial,data):
    """Replay only up to first output, before any altered feedback is needed."""
    for i,row in enumerate(data["exchanges"]):
        trial.session.last = row["sampled"]
        q,ref = (np.asarray(row[k][:5]) for k in ("q","ref"))
        trial.observe(2*i,q,ref)
        action = trial.choose(q,ref)
        if trial.active is not None:
            if trial.active!=data["active"]:
                raise ValueError("Different release time")
            return rounded(np.degrees(action[1:4]*trial.stride[1:4]))
        trial.acknowledge(np.asarray(row["issued"][:5]))
    raise ValueError("Missing first output")


def collect(model,folder):
    from .practice import Replay
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_bytes())
        if (d.get("wrist_relay",{}).get("profile")!="react1" or d["summary"].get("demo")
                or d["active"] is None or d["speed_deg_s"]!=100):
            continue
        rows = [r for r in d["exchanges"] if r["sampled"]>=d["active"]][:6]
        if len(rows)<6:
            continue
        q = np.asarray([r["q"][1:4] for r in rows])
        reference = np.asarray(rows[0]["ref"][1:4])
        room = np.minimum(reference-np.asarray(d["limits"])[1:4,0],np.deg2rad(8.))
        trial = Replay(model,d)
        step = np.degrees([np.subtract(r["issued"][1:4],r["ref"][1:4]) for r in rows[:-1]])
        if not np.allclose(opening(trial,d),step[0],atol=1.e-7):
            raise ValueError("Original opening did not replay")
        alternate = Replay(model,dict(d,strong_wrist="measured2"))
        staggered = opening(alternate,d)
        yield dict(name=path.name,profile=d.get("clearance","initial"),room=room,
                   t=np.array([r["sampled"]-d["active"] for r in rows]),
                   step=step,staggered=staggered,
                   measured=np.degrees(q-q[0]),vertical=trial.window.vertical)


def evaluate(record,policy,weights):
    """Use a fixed tape of subsequent increments, never inferred observations."""
    initial = record["step"]
    t,measured = record["t"],record["measured"]
    vertical = record["vertical"]
    proposed = policy.apply(np.radians(initial[0]),vertical,record["room"])
    changed = initial.copy()
    changed[0] = rounded(np.degrees(proposed))
    def stats(travel):
        lift = np.radians(travel)@vertical*1000
        return dict(first_ms=onset(t,travel),rise_67_mm=round(float(lift[2]),2),
                    rise_100_mm=round(float(lift[3]),2))
    def estimate(step):
        reference = np.clip(step.cumsum(axis=0),-np.degrees(record["room"]),8.)
        prediction = rounded((paths(reference)*weights).sum(axis=1))
        return dict(**stats(prediction),opening_deg=step[0].round(3).tolist(),
                    repeats=int((abs(step)<1.e-7).all(axis=1).sum()))
    offset = initial.copy()
    offset[0] = record["staggered"]
    return dict(file=record["name"],profile=record["profile"],observed=stats(measured),
                baseline=estimate(initial),redistributed=estimate(changed),staggered=estimate(offset))


def audit(folder):
    from .practice import CL694
    rows = list(collect(CL694(),folder))
    if len(rows)<8:
        raise ValueError("Need seven calibration logs and at least one later drop")
    weights = fit(rows[:7])
    policy = FirstMotion()
    results = []
    for i,row in enumerate(rows):
        if i>=7:
            results.append(evaluate(row,policy,weights))
        # A completed first exchange and encoder response from a previous
        # drop are the only information the next action selection can use.
        policy.observe(np.radians(row["step"][0]),np.radians(row["measured"][3]),row["t"][3])
    return results


def archive(folder=Path("artifacts/cl694_encounter_repeat")):
    """Describe archived actions only. No simulation data enter the adapter."""
    results = []
    for path in sorted(folder.glob("reset-*.json.gz")):
        with gzip.open(path) as f:
            record = json.load(f)["record"]
        tape = record["tape"]
        # CL694 table stride is 5.2 radians/second, sampled at 60 Hz.
        step = np.degrees(np.array(tape["actions"])[:,1:4]*5.2/60)
        q = np.degrees(np.asarray([row[1] for row in record["history"]])[:,1:4])
        first = int(np.flatnonzero((step<-.05).any(axis=1))[0])
        samples = q[first::2]-q[first]
        contact = next(event["time"] for event in tape["events"] if event["kind"]=="contact")
        results.append(dict(file=path.name,first_tick=first,
                            lead_ms=round(1000*(contact-first/60),1),
                            encoder_33_deg=samples[1].round(3).tolist(),
                            first_ms=onset(np.arange(len(samples))/30,samples)))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    args = parser.parse_args()
    print(json.dumps(dict(sim=archive(),real=audit(args.folder)),indent=2,allow_nan=False))

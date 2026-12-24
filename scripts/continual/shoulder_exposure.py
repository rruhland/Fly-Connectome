"""CL849. Offline simultaneous comparisons on public Desk 65 increments."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

import numpy as np

from .real_envelope import AXES, PUBLIC, STEP, counts

ROOT = Path("artifacts/cl849_shoulder_exposure")
STAGES = ("direction", "size", "current", "history", "gap")


def opportunities(record, activation):
    def angles(prefix):
        degrees = np.array([[float(r[f"{prefix}_{a}_deg"]) for a in AXES] for r in record])
        values = counts(degrees)
        assert abs(degrees - STEP*values).max() < .006  # published to .01 degree
        return values.astype(int)
    q, u = angles("enc"), angles("cmd")
    times = np.array([float(r["read_ms"]) for r in record])
    wrote = np.array([int(r["wrote"]) for r in record])
    last = int(np.flatnonzero(wrote)[-1])
    du = np.diff(u, axis=0, prepend=np.zeros_like(u[:1]))
    dq = np.diff(q, axis=0)
    assert times[0] == 0 and min(np.diff(times)) > 0 and not du[wrote == 0].any()
    for i in range(1, len(dq)):
        for j, axis in enumerate(AXES):
            previous, following = int(dq[i-1,j]), int(dq[i,j])
            if abs(previous) < 2:
                continue
            changes = du[max(i-2,0):i+1,j][::-1].tolist()
            held = not du[i].any()
            gap = int(u[i,j]-q[i,j])
            event = following*previous < 0 and abs(following) >= 2
            yield dict(activation=activation, interval=i, axis=axis, read=times[i],
                       dt=times[i+1]-times[i], prior_dt=times[i]-times[i-1],
                       previous=previous, following=following, changes=changes,
                       prior_pitch=dq[i-1].tolist(),
                       gap=gap, held=held, opposed=changes[0]*previous < 0,
                       beyond=gap*previous < 0, final=i >= last,
                       writes=wrote[max(i-2,0):i+1][::-1].tolist(),
                       event=event, robust=event and min(abs(previous),abs(following)) >= 3)


def exposure(rows):
    def count(group):
        return dict(n=len(group), events=sum(r["event"] for r in group),
                    robust_n=sum(abs(r["previous"])>=3 for r in group),
                    robust=sum(r["robust"] for r in group),
                    activations=len({r["activation"] for r in group}))
    groups = dict(all=rows, held=[r for r in rows if r["held"]],
                  changed=[r for r in rows if not r["held"]],
                  repeat=[r for r in rows if r["held"] and r["writes"][0]],
                  unwritten=[r for r in rows if not r["writes"][0]],
                  final=[r for r in rows if r["final"]],
                  opposed=[r for r in rows if r["opposed"]],
                  beyond=[r for r in rows if r["beyond"]],
                  neither=[r for r in rows if not (r["beyond"] or r["opposed"])])
    return {k:{axis:{direction:count([r for r in group if r["axis"] == axis
                                      and r["previous"]*sign > 0])
                     for direction,sign in (("negative",-1),("positive",1))}
               for axis in AXES} for k,group in groups.items()}


def depth(a,b):
    """Number of nested matching requirements met for a simultaneous opportunity."""
    if a["previous"]*b["previous"] < 0:
        return 0
    if (abs(a["previous"]) >= 4) != (abs(b["previous"]) >= 4):
        return 1
    if np.sign(a["changes"][0]) != np.sign(b["changes"][0]):
        return 2
    if len(a["changes"]) < 3 or not np.array_equal(np.sign(a["changes"]),np.sign(b["changes"])):
        return 3
    return 4 + int(np.sign(a["gap"]) == np.sign(b["gap"]))


def matched(rows):
    times = {}
    for r in rows:
        times.setdefault((r["activation"],r["interval"]),{})[r["axis"]] = r
    result = {}
    for level, label in enumerate(STAGES, 1):
        activations = {}
        pairs = shoulder_only = other_only = 0
        coverage = []
        for (visit, i), group in times.items():
            a = group.get("shoulder")
            if a is None:
                continue
            peers = [r for k,r in group.items() if k != "shoulder" and depth(a,r) >= level]
            if not peers:
                continue
            if a["event"]:
                coverage.append([visit,i])
            pairs += len(peers)
            shoulder_only += sum(a["event"] and not b["event"] for b in peers)
            other_only += sum(b["event"] and not a["event"] for b in peers)
            difference = int(a["event"]) - mean(int(b["event"]) for b in peers)
            activations.setdefault(visit,[]).append(difference)
        scores = {str(k):mean(v) for k,v in activations.items()}
        omit = [mean(v for k,v in scores.items() if k!=j) for j in scores] if len(scores)>1 else []
        result[label] = dict(pairs=pairs, reads=sum(map(len,activations.values())), coverage=coverage,
                             shoulder_only=shoulder_only, other_only=other_only, scores=scores,
                             positive=sum(v>0 for v in scores.values()), negative=sum(v<0 for v in scores.values()),
                             tied=sum(v==0 for v in scores.values()),
                             difference=mean(scores.values()) if scores else None,
                             leave_one=[min(omit),max(omit)] if omit else None)
    return result


def panel(records, ids):
    rows, intervals = [], 0
    for i in ids:
        tape = [r for r in records if int(r["id"])==i]
        intervals += len(tape)-1
        rows.extend(opportunities(tape,i))
    return dict(intervals=intervals, eligible=intervals-len(ids), rows=rows,
                exposure=exposure(rows), matched=matched(rows),
                matched_held=matched([r for r in rows if r["held"]]))


def study():
    data = subprocess.check_output(["git","show",PUBLIC])
    records = list(csv.DictReader(data.decode().splitlines()))
    return dict(source=PUBLIC, sha256=sha256(data).hexdigest(),
                r8=panel(records,range(51,59)), r7=panel(records,range(41,51)))


if __name__ == "__main__":
    start = process_time()
    report = study()
    (ROOT/"results.json").write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
    print("Python CPU",process_time()-start)

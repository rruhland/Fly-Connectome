"""CL1916. Chronological memory update on chosen trajectories only."""
from pathlib import Path
from hashlib import sha256
import json
import gzip
from time import process_time
import numpy as np
from . import rebound_curve as model

ROOT = Path("artifacts/cl1916_recognize_motion")
RESULT = ROOT/"results.json.gz"
REPORT = ROOT/"history.json.gz"
PLAN = ROOT/"PROTOCOL.md"
ROLES = ("rehearsal","mixed")
NAMES = (*ROLES,*model.MODES,"oracle")
SERIES = ("constant","speed","constant_first","speed_first")


def action(name,estimate):
    return int(name=="mixed") if name in ROLES else int(estimate[name]>=.70)


def run(records,name):
    out = []
    memory = model.Memory()
    for r in records:
        assert len(out)==r["i"]%6
        forecasts = memory.predict()
        if name=="oracle":
            j = int(r["mixed"]["n"]>r["rehearsal"]["n"])
        else:
            j = action(name,forecasts)
        choice = ROLES[j]
        out.append(dict(i=r["i"],j=j,estimate=forecasts.get(name),lessons=len(memory.rows),
                        n=r[choice]["n"],floor=r[choice]["floor"]))
        memory.update(r[choice]["lesson"])
    return out


def summarize(rows,trace):
    chosen = [r[ROLES[t["j"]]] for r,t in zip(rows,trace,strict=True)]
    n = np.array([s["n"] for s in chosen])
    assert len(n)==24 and [t["n"] for t in trace]==n.tolist()
    ref = np.array([[r[k]["n"] for r in rows] for k in ROLES])
    group = (n-ref).reshape(2,4,6).sum(2)
    movements = [s["motion"] for s in chosen if s["motion"]]
    tails = [s["complete"] for s in chosen if s["complete"] is not None]
    motion = {}
    for signal in ("measured","issued"):
        arm = [v[signal]["axes"]["arm"] for v in movements]
        length = [v["length"]-1 for v in movements]
        motion[signal] = dict(rapid=sum(v[signal]["rapid"] for v in movements),
                              **{key:np.average([r[key] for r in arm],weights=length)
                                 for key in ("speed","jerk","jerk_per_speed")})
    return dict(n=n.sum(),reach=[sum(n>=j) for j in range(1,9)],group=group,
                per_slot=n.reshape(4,6).sum(0),first=n[::6],omit=group.sum(1)-group.max(1),
                lost=[((n<j)&(ref>=j)).sum(1) for j in (1,2,3)],median=np.median(n),
                selected=sum(t["j"] for t in trace),peak=max(n),
                tail=[len(tails),np.mean(tails) if tails else None],motion=motion,
                **{m:sum(t[m] for t in chosen) for m in ("floor","high","strong")})


def main():
    data = json.loads(gzip.decompress(RESULT.read_bytes()))
    lookup = {(r["panel"],r["i"]):r for r in data["rows"]}
    assert len(lookup)==48
    report,paths = {},{}
    for k in SERIES:
        sequence = [SERIES[int(k.startswith("speed"))^int(k.endswith("first") and i%6 in (2,3))]
                    for i in range(24)]
        offers = [lookup[law,i] for i,law in enumerate(sequence)]
        traces = {name:sum([run(offers[i:i+6],name) for i in range(0,24,6)],[]) for name in NAMES}
        paths[k] = dict(laws=sequence,paths=traces)
        report[k] = {name:summarize(offers,trace) for name,trace in traces.items()}
    pins = {str(p):sha256(p.read_bytes()).hexdigest() for p in (RESULT,Path(__file__),Path(model.__file__),PLAN)}
    output = dict(report=report,paths=paths,pins=pins,cpu=process_time())
    with REPORT.open("xb") as f:
        f.write(gzip.compress(json.dumps(output,default=lambda x:x.tolist(),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()

"""CL1904. Independent grade of horizontal timing evidence, with no simulator import."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from . import shaft_clock as model, depth_practice, desk_pace
from .shaft_clock import cue, vertical, RULES

ROOT = Path("artifacts/cl1904_shaft_clock")
FILES = ("PROTOCOL.md", "FIT.md", "ARRIVAL.md")
RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
ARMS = ("control", "reaction")
WINDOWS = ("rise", "later")
HISTORIES = (("short", 0), ("short", 2), ("short", 5), ("lively", 1), ("lively", 3), ("lively", 4))


def pair(panel, i):
    if panel == "fresh":
        mode = "active" if i < 24 else "select"
        return [ROOT/k/f"{mode}-{i}.json.gz" for k in ARMS]
    ref = "cl1884_short_flight" if panel == "short" else "cl1882_depth_rescue"
    paths = ROOT.parent/ref, ROOT.parent/"cl1901_blade_reaction"/panel
    return [p/"online"/f"active-{i}.json.gz" for p in paths]


def load(path, files):
    cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
    receipt = json.loads(cost.read_bytes())
    assert receipt["pins"][str(path)] == sha256(path.read_bytes()).hexdigest()
    film, = json.loads(gzip.decompress(path.read_bytes()))
    files.extend([path,cost])
    samples, = receipt["receipts"]
    mid = {t:(a+b)/2 for t, _, a, b in samples if a <= b <= t}
    assert all(g["gate"]["stamp"] in mid for g in film["detections"])
    return film, mid


def observed(film):
    stop = next((j+1 for j,t in enumerate(film["trace"]) if t["stopped"]), len(film["trace"]))
    trace = film["trace"][:stop]
    enc = [(t["obs"]["now"], t["encoder"]) for t in trace]
    return film["detections"], enc


def windows(clock, views, enc):
    first = cue.observe(views, enc)
    if not first:
        return {}
    index = next(j for j, t in enumerate(enc) if t[0] == first["time"])
    out = {}
    for label, j in zip(WINDOWS, (index, min(len(enc)-1,index+2)), strict=True):
        now = enc[j][0]
        part = [v for v in views if v["gate"]["read"] <= now]
        row = clock.read(part, enc[:j+1])
        assert row["confirmed"] == first["time"]
        out[label] = row
    return out


def arrival(clock, trace, views, enc):
    for j, t in enumerate(trace[:len(enc)]):
        if (t["choice"] and t["effect"]["n"] == 1 and t["effect"]["request"]
                and t["effect"]["ratio"] is not None):
            now = t["obs"]["now"]
            part = [v for v in views if v["gate"]["read"] <= now]
            row = clock.read(part, enc[:j+1])
            if not row:
                return
            assert now == enc[j][0]
            original = now+t["choice"]["originalH"]/30
            assert abs(original+.5-t["effect"]["request"]["time"]) < 1e-7
            return dict(at=now, predicted={k:original+.040-lag for k,lag in row["offsets"].items()})


def score(clock, film, mid):
    views, enc = observed(film)
    early = windows(clock, views, enc)
    forecast = arrival(clock, film["trace"], views, enc)
    lesson = clock.learn(views, enc)
    # Physical timestamps, ages and contacts stay on the evaluator side.
    second = film["contacts"][1]["time"] if len(film["contacts"]) > 1 else None
    if early:
        exact = cue.observe(views, enc, {"exact":lambda stamps:np.array([mid[t] for t in stamps])})
        assert exact["time"] == early["rise"]["confirmed"]
        # If a read consumed multiple images, find the one that confirmed the low.
        visible = [v for v in views if v["ball"] and v["face"]]
        gate = next(b["gate"] for a,b in zip(visible, visible[1:])
                    if a["gate"]["stamp"] == exact["low"] and b["gate"]["read"] == exact["time"])
        stamp = gate["stamp"]
        for info in early.values():
            info.update(age=stamp-mid[stamp], lead=None if second is None else second-info["at"])
            info["residual"]["exact"] = exact["estimate"]["exact"]
    if forecast and second is not None:
        forecast.update(lead=second-forecast["at"],
                        errors={k:1000*(v-second) for k,v in forecast["predicted"].items()})
    active = next((t["obs"]["now"] for t in film["trace"] if t["started"]), None)
    assert active == next((v["gate"]["read"] for v in views if v["gate"]["verified"]), None)
    return dict(start=active, early=early, lesson=lesson, forecast=forecast, second=second)


def history(name, indexes, files):
    clocks = [model.Clock() for _ in ARMS]
    out = []
    for j, (panel, i) in enumerate(indexes):
        rows = [load(path, files) for path in pair(panel, i)]
        a,b = [r for r,m in rows]
        assert all(a[k] == b[k] for k in ("seed", "warm", "idle", "prefix", "level", "angle"))
        if panel == "fresh":
            assert a["seed"] == 190401+i
        assert all(a["contacts"][0][k] == b["contacts"][0][k] for k in
                   ("time", "speed", "radius", "z", "outgoing"))
        assert all("reaction" in h for h in b["contacts"])
        assert all("reaction" not in h for h in a["contacts"])
        for k, (film, mid), clock in zip(ARMS,rows,clocks,strict=True):
            out.append(dict(seed=a["seed"], history=name, slot=j, reaction=k=="reaction",
                            **score(clock, film, mid)))
    return out


def metrics(data, when):
    rows = [(r,r["early"][when]) for r in data if when in r["early"]]
    usable = [(r,s) for r,s in rows if all(x is not None for x in s["residual"].values())]
    rules = {}
    for key in (*RULES,"exact"):
        wrong = [r for r,s in usable if (s["residual"][key] >= 1.) != r["reaction"]]
        false = sum(not r["reaction"] for r in wrong)
        target = [1000*abs(s["offsets"][key]-s["age"]) for _,s in usable] if key!="exact" else []
        rules[key] = dict(total=len(wrong), false=false, missed=len(wrong)-false,
                          mae_ms=np.mean(target) if target else None,
                          by_history={g:sum(r["history"]==g for r in wrong)
                                      for g in sorted({r["history"] for r in data})})
    lead = [s["lead"]*1000 for r,s in usable if s["lead"] is not None]
    return dict(offers=len(data), active=sum(r["start"] is not None for r in data), seen=len(rows),
                readable=len(usable), positive=sum(r["reaction"] for r,s in usable),
                timed=len(lead), ontime=sum(t>0 for t in lead), lead_ms=np.median(lead) if lead else None,
                fitted=sum(s["diagnostic"]["fitted"] for r,s in usable), rules=rules)


def predictions(data):
    issued = [r["forecast"] for r in data if r["forecast"]]
    second = [s for s in issued if "lead" in s]
    active = [s for s in second if s["lead"]>0]
    if not active:
        return dict(offers=len(data), issued=len(issued), timely=0)
    return dict(offers=len(data), issued=len(issued), timely=len(active), missing=len(issued)-len(second),
                late=len(second)-len(active), median_ms=1000*np.median([s["lead"] for s in active]),
                mae={k:np.mean([abs(s["errors"][k]) for s in active]) for k in RULES},
                bias={k:np.mean([s["errors"][k] for s in active]) for k in RULES})


def summaries(rows):
    report = {}
    for j in ("all","later",*sorted({r["slot"] for r in rows})):
        subset = [r for r in rows if j=="all" or r["slot"]==j or (j=="later" and r["slot"]>0)]
        report[str(j)] = dict(arrival=predictions(subset), **{k:metrics(subset,k) for k in WINDOWS})
    return report


def desk(pins):
    marks, pins[desk_pace.DESK] = desk_pace.load()
    source = desk_pace.DESK.replace("optical.csv","readings.csv")
    raw = subprocess.check_output(["git","show",source])
    pins[source] = sha256(raw).hexdigest()
    lines = list(csv.DictReader(raw.decode().splitlines()))
    out = []
    for i, samples in marks.items():
        pts = [p for p in samples if p.kept and p.read>=0]
        confirmation = next((c.read for a,b,c in zip(pts,pts[1:],pts[2:])
                             if b.gap<min(3.8,a.gap,c.gap) and c.stamp-a.stamp<=170.),None)
        readings = [r for r in lines if int(r["id"])==i]
        row = dict(index=i, confirmed=confirmation)
        out.append(row)
        if confirmation is None:
            continue
        t = np.array([float(r["read_ms"]) for r in readings])
        q = np.array([[float(r[f"enc_{k}_deg"]) for k in ("shoulder","elbow","wrist")] for r in readings])
        depth = model.target(q)[:,0]
        start = list(t).index(confirmation)
        for label, j in zip(WINDOWS,(start,min(len(t)-1,start+2)),strict=True):
            side = [p.stamp for p in samples if p.read>=0 and p.read<=t[j] and p.stamp>=55.
                    and p.gap is not None and abs(p.gap)>=3.8]
            y = np.interp(np.array(side)-55.,t[:j+1],depth[:j+1])
            row[label] = dict(readings=j+1, span_mm=np.ptp(depth[:j+1]), stamps=len(side),
                              projected_mm=np.ptp(y) if len(y) else None)
    return out


def save(path, data):
    x = json.dumps(data, allow_nan=False, default=lambda z:z.tolist(), indent=2).encode()+b"\n"
    if path.suffix == ".gz":
        x = gzip.compress(x, mtime=0)
    if path.exists():
        assert path.read_bytes() == x
    else:
        with path.open("xb") as f:
            f.write(x)


def main():
    files = [ROOT/k for k in FILES]+[Path(__file__), Path(__file__).with_name("shaft_clock_panel.py"),
              *(Path(m.__file__) for m in (model, depth_practice, desk_pace, cue, vertical, cue.opening_replay))]
    branch = {}
    support = desk(branch)
    archive, fresh = [], []
    for name,g in HISTORIES:
        archive.extend(history(name+str(g), [(name,i) for i in range(4*g,4*g+4)], files))
    for g in range(4):
        fresh.extend(history(str(g), [("fresh",i) for i in range(5*g,5*g+5)], files))
    holds = []
    for i in (24,25):
        for f in pair("fresh",i):
            row, _ = load(f,files)
            assert row["level"] is None and not any(t["started"] for t in row["trace"])
            assert not row["contacts"] and not windows(model.Clock(), *observed(row))
            holds.append(row["seed"])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    save(RESULT, dict(archive=archive, fresh=fresh, holds=holds, desk=support, pins=pins, historical=branch))
    save(SUMMARY, dict(archive=summaries(archive), fresh=summaries(fresh), desk=support, holds=holds))


if __name__ == "__main__":
    main()

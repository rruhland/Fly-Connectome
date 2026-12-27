"""CL1901. Score matched histories and the public blade-motion cue offline."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np

from . import blade_reaction as study, opening_replay
from .blade_reaction import ROOT

DATA = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
ARMS = ("original_online", "reaction_online", "original_fixed", "reaction_fixed")
AGES = ("40", "10", "70", "raw")
BANDS = ((13., 2.6, .47), (30., 5.5, .25))


def projected(readings, samples, now):
    """Encoder-only blade displacement. Use a modal filter on linear segments."""
    stream = [(t, q) for t, q in readings if t <= now]
    if len(stream) < 2 or samples[0] < stream[0][0] or samples[-1] > stream[-1][0]:
        return
    t, q = zip(*stream, strict=True)
    if np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing camera or encoder time")
    grid = np.union1d(t, samples)
    z = np.interp(grid, t, np.array(q)@opening_replay.LEVER)
    height = z.copy()
    dt = np.diff(grid)
    speed = np.diff(z)/dt
    for w, d, gain in BANDS:
        c = np.exp(-d*dt)*np.cos(w*dt)
        s = np.exp(-d*dt)*np.sin(w*dt)/w
        x = v = 0.
        for i, (r, a, b) in enumerate(zip(speed, c, s, strict=True), 1):
            x, v = (a+d*b)*x+b*(v-r), r+(a-d*b)*(v-r)-(w*w+d*d)*b*x
            height[i] += gain*x
    return np.interp(samples, grid, height)


def observe(detections, encoders, clocks=None):
    """Return apparent excess downward movement on the first confirming image."""
    held, visible = [], []
    for ix, d in enumerate(detections):
        g = d["gate"]
        if g["stamp"] > g["read"]:
            raise ValueError("Unavailable exposure")
        if not g["verified"] and len(held) < 5:
            if d["ball"] and d["face"]:
                held.append(d["ball"][2])
            else:
                held.clear()
        if g["verified"]:
            start = g["read"]
            break
        if d["ball"] and d["face"]:
            visible.append((g["read"], g["stamp"], d["face"][1], d["face"][1]-d["ball"][1]))
    else:
        return
    if len(held) != 5 or min(held) <= 0:
        return
    scale = 20./np.median(held)
    visible = [p for p in visible if p[0] >= start-.10]
    for d in detections[ix:]:
        g = d["gate"]
        if g["read"] < start or g["stamp"] <= (visible[-1][1] if visible else -np.inf):
            continue
        if g["stamp"] > g["read"]:
            raise ValueError("Unavailable exposure")
        if not d["ball"] or not d["face"]:
            continue
        visible.append((g["read"], g["stamp"], d["face"][1], d["face"][1]-d["ball"][1]))
        if len(visible) < 3:
            continue
        a, b, c = visible[-3:]
        if c[1]-a[1] > .170 or not b[3] < min(a[3], c[3], 76./scale):
            continue
        reference = visible[-5:-2]
        samples = np.array([x[1] for x in reference+[c]])
        drop = scale*(c[2]-np.mean([x[2] for x in reference]))
        estimate = {"raw":drop}
        for age in AGES[:-1]:
            z = projected(encoders, samples-float(age)*.001, c[0])
            estimate[age] = None if z is None else drop+z[-1]-np.mean(z[:-1])
        for key, transform in (clocks or {}).items():
            z = projected(encoders, transform(samples), c[0])
            estimate[key] = None if z is None else drop+z[-1]-np.mean(z[:-1])
        return dict(time=c[0], low=b[1], estimate=estimate)


def sight(panel, i, role, files):
    folder = ROOT/panel if role == "reaction_online" else ROOT.parent/(
        "cl1884_short_flight" if panel == "short" else "cl1882_depth_rescue")
    path = folder/"online"/f"active-{i}.json.gz"
    files.append(path)
    film, = json.loads(gzip.decompress(path.read_bytes()))
    cue = observe(film["detections"], [(t["obs"]["now"], t["encoder"]) for t in film["trace"]])
    if cue and len(film["contacts"]) > 1:
        cue["lead"] = 1000*(film["contacts"][1]["time"]-cue["time"])
    return cue


def optics(cues):
    out = {}
    for age in AGES:
        side = {}
        for role in ARMS[:2]:
            data = [c[role] for c in cues if c[role] and c[role]["estimate"][age] is not None]
            vals = [d["estimate"][age] for d in data]
            lead = [d["lead"] for d in data if "lead" in d]
            side[role] = dict(n=len(vals), flagged=sum(x >= 1. for x in vals),
                              median_mm=np.median(vals) if vals else None, timed=len(lead),
                              lead_ms=np.median(lead) if lead else None, before=sum(t > 0 for t in lead))
        pairs = [(c[ARMS[1]]["estimate"][age], c[ARMS[0]]["estimate"][age])
                 for c in cues if all(c[k] and c[k]["estimate"][age] is not None for k in ARMS[:2])]
        out[age] = dict(side, pairs=len(pairs), larger=sum(a>b for a,b in pairs),
                        median_delta=np.median([a-b for a,b in pairs]) if pairs else None)
    return out


def contrast(rows, left, right, metric="n"):
    a, b = (np.array([fn(r)[metric] for r in rows]) for fn in (left, right))
    delta = a-b
    groups = {}
    for row, v in zip(rows, delta, strict=True):
        key = row["panel"]+str(row["i"]//4)
        groups[key] = groups.get(key, 0)+v
    return dict(gains=delta.clip(min=0).sum(), losses=(-delta).clip(min=0).sum(),
                new=((a>0)&(b==0)).sum(), lost=((a==0)&(b>0)).sum(), by_history=groups,
                omit_best=delta.sum()-max(groups.values()), changed=np.count_nonzero(delta))


def total(rows, arm):
    cases = [r[arm] for r in rows]
    n = np.array([c["n"] for c in cases])
    active = [c["matched"] for c in cases if c["matched"]]
    travel = [c["tail500"] for c in cases if c["tail500"] is not None]
    stats = dict(scores=n, reach=[sum(n>=j) for j in (1,2,3,4,8)], median=np.median(n),
                 stages=[n[j::4].sum() for j in range(4)], started=len(active), tails=len(travel),
                 mean_tail=np.mean(travel) if travel else None,
                 **{k:sum(c[k] for c in cases) for k in ("n","floor","high","strong")})
    for key in ("issued", "measured"):
        ok = [x for x in active if x[key]["axes"]["arm"]["jerk_per_speed"] is not None]
        stats[key] = dict(rapid=sum(x[key]["rapid"] for x in active),
                          **{k:np.average([x[key]["axes"]["arm"][k] for x in ok],
                                         weights=[x["length"]-1 for x in ok])
                             for k in ("speed", "jerk_per_speed")})
    return stats


def compare(rows):
    out = {k:total(rows, k) for k in ARMS}
    tasks = dict(physical=(lambda r:r[ARMS[0]]["other"], lambda r:r[ARMS[0]]),
                 responsive=(lambda r:r[ARMS[1]], lambda r:r[ARMS[0]]),
                 original_updates=(lambda r:r[ARMS[0]], lambda r:r[ARMS[2]]),
                 reaction_updates=(lambda r:r[ARMS[1]], lambda r:r[ARMS[3]]))
    out["changes"] = {k:{metric:contrast(rows, *pair, metric) for metric in ("n", "floor")}
                      for k, pair in tasks.items()}
    out["first"] = {k:{m:sum(r["first"][k][m] is not None for r in rows)
                       for m in ("obs", "issued", "measured")} for k in rows[0]["first"]}
    direct = []
    for r in rows:
        a, b = r[ARMS[0]], r[ARMS[1]]
        h = a["other"]
        if a["n"] != b["n"] or a["n"] != h["n"]:
            direct.append(dict(seed=r["seed"], values=[a["n"], h["n"], b["n"], b["other"]["n"]],
                               floor=[a["floor"], h["floor"], b["floor"], b["other"]["floor"]]))
    out["different"] = direct
    return out


def main():
    data = json.loads(gzip.decompress(DATA.read_bytes()))
    assert [(r["panel"], r["i"]) for r in data["rows"]] == [(k,i) for k,i in study.roster() if i<24]
    files = [DATA, Path(__file__), Path(opening_replay.__file__), ROOT/"OPTICS.md"]
    cues = [dict(seed=r["seed"], **{k:sight(r["panel"], r["i"], k, files) for k in ARMS[:2]})
            for r in data["rows"]]
    result = dict(cues=cues, optics=optics(cues), all=compare(data["rows"]),
                  **{name:compare([r for r in data["rows"] if r["panel"] == name]) for name in study.GROUPS})
    result["pins"] = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    text = json.dumps(result, default=lambda x:x.tolist(), allow_nan=False, indent=2)+"\n"
    if SUMMARY.exists():
        assert text == SUMMARY.read_text()
    else:
        with SUMMARY.open("x") as f:
            f.write(text)


if __name__ == "__main__":
    main()

"""CL2015. Audit carried observations, matched changes and movement cost."""
from pathlib import Path
import json

import numpy as np

from . import rival_window as actor, rally_reuse_score as metrics
from .rally_rebuild_teacher import read, pins, cpu

ROOT = Path("artifacts/cl2015_rival_window")
OUT = ROOT/"summary.json"
PANELS = ("earlier", "next", "settle")


def audit(panel, data):
    """Re-read the recorded public frames and verify every memory state."""
    folder = ROOT.parent/("cl1993_rival_confirm" if panel=="settle" else "cl2000_rival_pressure")
    carry = actor.Memory()
    records = iter(data["rows"])
    speed = np.array(data["speed"])
    step = np.array(data["limits"][0])
    for i in range(24):
        g = read(folder/f"{panel}-{i}.json.gz")["game"]
        reset = actor.Memory()
        trials = {r["cue"]:r for r in g["trials"] if r.get("branch")=="wide" and r["trigger"] is None}
        for r in g["requests"]:
            t = r["tick"]
            if t not in trials:
                continue
            a = trials.pop(t)
            offset = 0
            for k,p in enumerate(g["points"]):
                if t<offset+len(p["obs"]):
                    break
                offset+=len(p["obs"])
            j = sum(offset<=v["tick"]<t for v in g["requests"])
            row = next(records)
            assert row["index"]==[i,k,j] and row["f"]==r["choice"]["f"]
            f = row["f"]
            assert row["prior"]==carry.count and row["reset"]==reset.count
            assert row["strength"]==actor.strengths(f, carry, reset)
            assert row["predicted"]==carry.predict(f)
            n = min(row["n"], *(len(s["q"]) for s in row["result"].values()))
            tape = np.asarray(row["result"]["stock"]["tape"])
            np.testing.assert_allclose(tape[:n], np.asarray(p["actions"][t-offset:t-offset+n])[:, :5],
                                       rtol=0., atol=1.e-8)
            for name, amount in row["strength"].items():
                commands = actor.command(tape, row["code"], step, speed, amount, np.sign(f[0]),
                                         brief=name=="brief")
                np.testing.assert_allclose(commands[:n], row["result"][name]["tape"][:n],
                                           rtol=0., atol=1.e-8)
            visible = [(lag, z) for lag, obs in enumerate(p["obs"][t-offset:t-offset+75])
                       if (z:=actor.depth(obs[1])) is not None]
            lag, depth = visible[0] if visible else (None, None)
            assert row["observed"]==lag and row["depth"]==depth
            if lag is not None:
                assert a["cue"]==t and lag>0
                assert all(v["tick"]>t+lag for v in g["requests"] if v["tick"]>t)
            carry.record(f, depth)
            reset.record(f, depth)
        assert not trials
    assert next(records, None) is None


def awards(row, role):
    grades = row["result"][role]["grades"]
    assert len(grades)==3
    return np.array([g["win"] for g in grades], dtype=int)


def difference(rows, name, control):
    wins = []
    lost = []
    games = np.zeros(24,dtype=int)
    for row in rows:
        delta = awards(row, name)[0]-awards(row, control)[0]
        key = row["index"]
        games[key[0]] += delta
        if delta:
            (wins if delta>0 else lost).append(key)
    return dict(gained=wins, displaced=lost, net=int(games.sum()), trimmed=int(games.sum()-games.max()))


def report(rows, name):
    grades = [r["result"][name]["grades"][0] for r in rows]
    wins = np.stack([awards(r, name) for r in rows])
    native = [r["native"] for r in rows]
    first = [i for i,r in enumerate(rows) if i==0 or r["index"][0]!=rows[i-1]["index"][0]]
    return dict(awards=wins.sum(0).tolist(), hits=sum(g["hit"] for g in grades),
                stable=int(wins.all(axis=1).sum()), first=int(wins[first,0].sum()),
                first_five=int(wins[:5,0].sum()),
                genuine_gains=sum(bool(w[0]) and not n for w,n in zip(wins,native,strict=True)),
                **difference(rows,name,"stock"))


def movement(rows):
    points = {k:[] for k in rows[0]["result"]}
    for r in rows:
        n = min(r["n"], *(len(z["q"]) for z in r["result"].values()))
        assert n>=4
        for name,z in r["result"].items():
            points[name].append(dict(actions=z["tape"][:n-1],obs=[[None,None,q] for q in z["q"][:n]]))
    return {k:metrics.motion([dict(points=v)]) for k,v in points.items()}


def gap(rows, name):
    def relative(r):
        a = r["result"][name]["grades"][0]["approach"]
        return [(a[1]-a[4])*np.sign(r["f"][0]),a[3]-a[6]]
    observed = 1000.*np.array([relative(r) for r in rows])
    return dict(inside=int(sum(observed[:,0]<0)), above=int(sum(observed[:,1]>0)),
                median_mm=np.median(observed,axis=0).tolist(),
                absolute_mm=np.mean(abs(observed),axis=0).tolist())


def medial(rows, other, offset):
    subset = [r for r in rows if abs(r["f"][0])<.18]
    expanded = []
    for base, a, b in zip(subset,other,offset,strict=True):
        assert base["index"]==a["index"]==b["index"]
        assert base["result"]["stock"]==a["result"]["stock"]==b["result"]["stock"]
        assert len(b["oracle"])==63
        assert b["oracle"][0]==int(base["native"])
        additions = dict(a["result"])
        additions["clock"] = additions["low" if base["f"][2]<.5 else "rejoin"]
        additions.update({"shift_"+k:v for k,v in b["result"].items() if k!="stock"})
        expanded.append(dict(base, result={**base["result"],**additions}))
    names = expanded[0]["result"].keys()
    return dict(n=len(subset), controls={k:report(expanded,k) for k in names},
                motion=movement(expanded), gap={k:gap(expanded,k) for k in names},
                feasible=sum(any(r["oracle"]) for r in offset),
                missing=[r["index"] for r in offset if not any(r["oracle"])])


def analyze():
    files = {Path(__file__),Path(actor.__file__),Path(metrics.__file__),Path(read.__code__.co_filename)}
    panels = {}
    total = checks = 0
    files.add(ROOT/"CLOCK.md")
    inputs = []
    for path in (ROOT/"medial.json.gz",ROOT/"offset.json.gz"):
        d = read(path)
        assert pins(d["pins"])==d["pins"]
        files.update([path,*map(Path,d["pins"])])
        total += d["cpu"]
        checks += d["checks"]
        inputs.append(d["panels"])
    for panel in PANELS:
        path = ROOT/f"{panel}.json.gz"
        data = read(path)
        assert pins(data["pins"])==data["pins"]
        files.update([path,*map(Path,data["pins"])])
        audit(panel, data)
        rows = data["rows"]
        by_role = {name:report(rows,name) for name in actor.ROLES}
        direct = {name:difference(rows,"carry",name) for name in ("reset","frozen","brief")}
        medial_results = medial(rows, *(x[panel] for x in inputs))
        visible = [r for r in rows if r["depth"] is not None]
        error = dict(carry=float(np.mean([abs(r["depth"]-r["predicted"]) for r in visible])),
                     frozen=float(np.mean([abs(r["depth"]-.44) for r in visible])))
        panels[panel] = dict(n=len(rows), read=sum(r["depth"] is not None for r in rows),
                             stopped=[r["index"] for r in rows if r["native"] and not awards(r,"stock")[0]],
                             controls=by_role, direct=direct, motion=movement(rows), checks=data["checks"],
                             depth_mae=error, medial=medial_results)
        checks += data["checks"]
        total += data["cpu"]
    blend_path = ROOT/"blend.json.gz"
    combined = read(blend_path)
    assert pins(combined["pins"])==combined["pins"]
    files.update([blend_path,*map(Path,combined["pins"])])
    summaries = {}
    for panel, rows in combined["panels"].items():
        if panel in PANELS:
            assert len(rows)==panels[panel]["medial"]["n"]
        summaries[panel] = dict(n=len(rows), controls={k:report(rows,k) for k in rows[0]["result"]},
                                motion=movement(rows), gap={k:gap(rows,k) for k in rows[0]["result"]},
                                direct={k:difference(rows,"carry",k) for k in ("reset","frozen")})
    total += combined["cpu"]
    checks += combined["checks"]
    return dict(panels=panels, blend=summaries, checks=checks, pins=pins(files), cpu=total+cpu())


if __name__=="__main__":
    result = analyze()
    with OUT.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["checks"], result["cpu"])

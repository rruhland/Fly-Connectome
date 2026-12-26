"""CL1447. Archive-only localization of rapid direction changes."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

ROOT = Path("artifacts/cl1447_departure_turns")
NEW = Path("artifacts/cl1442_renew_motion")
OLD = dict(cl1434=Path("artifacts/cl1434_lively_surface"), cl1420=Path("artifacts/cl1420_as_placed"))
AXES = ("pan", "shoulder", "elbow", "wrist", "roll")
EPS = 1e-9


def turns(values):
    prior = 0
    last = -100
    changes = {}
    for i, (x, y) in enumerate(zip(values, values[1:]), 1):
        speed = (y-x)*30
        if abs(speed) <= 3:
            continue
        if speed*prior < 0:
            changes[i] = (speed > 0, i-last <= 3)
            last = i
        prior = speed
    return changes


def alerts(trace):
    stamp = None
    missing = set()
    cuts = {}
    previous = None
    for i, t in enumerate(trace):
        obs = t["obs"]
        for point, (time, _) in zip(obs["samples"], obs["frames"], strict=True):
            assert time <= obs["now"] + EPS
            stamp = time if point else None
            if t["started"] and point and point["z"] < 0 and point["vz"] < 0:
                cuts.setdefault("below", i)
            if t["started"] and point:
                y = point["y"]
                if abs(y) > .076:
                    cuts.setdefault("edge", i)
                request = t["effect"]["request"] if t["effect"] else None
                if previous and request and request["time"] > obs["now"]+.5:
                    slope = (y-previous["y"])/(point["t"]-previous["t"])
                    landing = y+slope*(request["time"]-point["t"])
                    if slope*y>0 and abs(landing)>.076:
                        cuts.setdefault("forward", i)
            previous = point
        if t["started"] and (stamp is None or obs["now"] - stamp >= .070):
            missing.add(i)
            cuts.setdefault("blank", i)
    original = [cuts[k] for k in ("below","blank") if k in cuts]
    if original:
        cuts["either"] = min(original)
    return missing, cuts


def block(r):
    trace = r["trace"]
    i = next(j for j,t in enumerate(trace) if t["issued"][1:4] != r["prefix"]["origin"][1:4])
    stop = next((j for j in range(i,len(trace)) if trace[j]["stopped"]), len(trace))
    assert i and trace[i]["started"]
    return trace[:stop], i-1


def profile(r, n):
    tr, start = block(r)
    missing, cuts = alerts(tr)
    times = [t["obs"]["now"] for t in tr]
    contacts = r["contacts"]
    hits = 0
    for c in contacts[1:]:
        if c["speed"] <= .05 or c["rise"] < .045:
            break
        hits += 1
    first = contacts[0]["time"]
    score = contacts[hits]["time"]
    end = contacts[-1]["time"]
    renewed = {i for i,t in enumerate(tr) if t.get("renewed")}
    revisions = {i for i in range(1,len(tr)) if tr[i]["effect"] and tr[i-1]["effect"]
                 and tr[i]["effect"]["n"] != tr[i-1]["effect"]["n"]}
    rows = []
    for a, axis in enumerate(AXES):
        sent, actual = [turns([t[k][a] for t in tr[start:]]) for k in ("issued", "measured")]
        for kind, events in (("issued", sent), ("measured", actual)):
            for j,(sign, rapid) in events.items():
                if not rapid:
                    continue
                i = start+j
                lag = next((d for d in range(1,5) if j-d in sent and sent[j-d][0]==sign), None)
                source = ("rapid" if sent[j-lag][1] else "ordinary") if lag else "none"
                phase = "out" if times[i]>end+EPS else "late" if times[i]>score+EPS else "prefix"
                rows.append(dict(kind=kind, axis=axis, i=i, phase=phase, suffix=j>=n,
                                 renewed=i in renewed, updated=bool({i-1,i} & revisions),
                                 matched=source if kind=="measured" else None,
                                 lag=lag if kind=="measured" else None,
                                 unsupported=i in missing, contact=sum(c["time"]<=times[i]+EPS for c in contacts),
                                 cut=[key for key,v in cuts.items() if i>v or (i==v and kind=="issued")]))
    return dict(seed=r["seed"], hits=hits, ticks=len(tr)-start-1, shared=n-1, events=rows,
                alerts={k:dict(i=v, first=times[v]<first-EPS, prefix=times[v]<score-EPS,
                               contact=times[v]<end-EPS) for k,v in cuts.items()})


def summary(rows):
    result = dict(ticks=sum(r["ticks"] for r in rows), shared=sum(r["shared"] for r in rows))
    for key in ("blank","below","either","edge","forward"):
        flagged = {r["seed"]:r["alerts"][key] for r in rows if key in r["alerts"]}
        result[key] = dict(n=len(flagged), **{k:[s for s,v in flagged.items() if v[k]]
                                               for k in ("first","prefix","contact")})
    for kind in ("issued","measured"):
        for scope in ("shared","suffix"):
            ev = [e for r in rows for e in r["events"] if e["kind"]==kind and e["suffix"]==(scope=="suffix")]
            result[kind+"_"+scope] = dict(n=len(ev), **{k:dict(Counter(e[k] for e in ev))
                                       for k in ("axis","phase","contact","matched") if k!="matched" or kind=="measured"},
                                       **{k:sum(e[k] for e in ev) for k in ("unsupported","renewed","updated")},
                                       cuts=dict(Counter(k for e in ev for k in e["cut"])))
    return result


def run():
    meta = NEW/"results.json"
    ref = json.loads(meta.read_bytes())
    files = [meta, ROOT/"PROTOCOL.md", Path("scripts/continual/departure_turns.py"),
             Path("tests/test_departure_turns.py")]
    out = {}
    for panel, old in OLD.items():
        for mode in ("vision","frozen"):
            comp = ref["results"][panel]["comparisons"][mode]
            pair = {"learner":[], "reset":[]}
            for g in range(4):
                blocks = []
                for folder in (NEW/panel, old):
                    path = folder/mode/"local"/f"part-{g}.json.gz"
                    files.append(path)
                    assert sha256(path.read_bytes()).hexdigest()==ref["pins"][str(path)]
                    data = json.loads(gzip.decompress(path.read_bytes()))
                    assert [r["offer"] for r in data]==list(range(9))
                    assert not any(t["started"] for t in data[-1]["trace"])
                    blocks.append(data[:-1])
                for a,b in zip(*blocks, strict=True):
                    assert all(a[k]==b[k] for k in ("seed","angle","offer","level","release_z","mode","flex","sign"))
                    n = min(len(tr)-i for tr,i in map(block,(a,b)))
                    for k,r in zip(pair,(a,b),strict=True):
                        item = profile(r,n)
                        assert item["hits"]==comp["active" if k=="learner" else "original"]["runs"][str(r["seed"])]
                        pair[k].append(item)
            summaries = {k:summary(rows) for k,rows in pair.items()}
            for k,s in summaries.items():
                for kind in ("issued","measured"):
                    stats = comp["contrast"][kind][k]
                    assert abs(s["shared"]/30-stats["seconds"])<EPS
                    for axis,v in stats["rates"].items():
                        est = s[kind+"_shared"]
                        count = est["n"] if axis=="arm" else est["axis"].get(axis,0)
                        assert abs(count-v["fast"]*stats["seconds"])<EPS
            out[panel+"_"+mode] = dict(summary=summaries, rows=pair, **{k:comp["contrast"][k] for k in ("gain","loss")})
    return dict(results=out, pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files})


if __name__=="__main__":
    start = process_time()
    output = json.dumps(run(), sort_keys=True, allow_nan=False)+"\n"
    dest = ROOT/"results.json"
    if dest.exists():
        assert dest.read_text()==output
    else:
        with dest.open("x") as f:
            f.write(output)
    print("CPU seconds",process_time()-start)

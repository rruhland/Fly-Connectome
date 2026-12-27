"""CL1874. Public timing checks and independent contact grading on the CL1869 archive."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

import numpy as np


ROOT = Path("artifacts/cl1874_return_phase")
SOURCE = Path("artifacts/cl1869_cycle_entry/results.json.gz")
REPEAT = Path("artifacts/cl1872_entry_repeat/results.json.gz")
LOCKS = {
    REPEAT: "080bf3932d8e67038e9182a89b4111adc4c33f26eb2f89f5f92d2aa6f8a40063",
    ROOT/"VALIDATE.md": "ed297150c39330b1ed5ad42cf4344f411c8129417fd8623633f813595794d6ea",
    SOURCE: "945b7de27dfbc53a0040c60e6dbf25d91eafb3691877b3529df7063a02a305be",
    ROOT/"PROTOCOL.md": "38ff5288e9feed75a7144d9e2fcd28be162e470e26ce1c407fbc034229a1cb41",
    ROOT/"EDGE.md": "8ef246ec0f6bfb54e53f1fac10191ba689ee87f9c5199ea5002cfba9a43e66fe",
}
ROLES = ("landing", "join")
STEP = 360 / 4096


def public(read, phase, period, cue, shaft):
    """Both projections in observer reads. Effect time includes 15 Ready intervals."""
    remaining = (1-phase)*period
    due = None if cue is None else 30*cue["time"]-15
    drift = {}
    if shaft:
        for label, sign in (("forward", 1), ("still", 0), ("reverse", -1)):
            drift[label] = 1000*(shaft["y"] + sign*remaining*shaft["vy"]/30)
    return dict(read=read, phase=phase, cycle=read+remaining, due=due, drift=drift,
                delay=None if due is None else due-read-remaining)


def forecasts(trace):
    out = {}
    for t in trace:
        d = t.get("discovery")
        if not d:
            continue
        e = t["effect"]
        key = "entry" if not out else "revision" if e["n"] == 2 else None
        if key:
            cue = e["cue"] if key == "entry" else e["request"]
            out[key] = public(t["i"], d["phase"], d["period"], cue, t["obs"]["shaft"])
            if key == "revision":
                break
    return out


def grade(c, stop, height=.045, powered=True):
    if c is None:
        return "absent"
    if stop is not None and c["time"] >= stop:
        return "expired"
    slow = powered and c["speed"] <= .05
    if c["rise"] < height:
        return "both" if slow else "rise"
    return "speed" if slow else "pass"


def read(path, locks, pins):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    assert locks[str(path)] == digest
    pins[str(path)] = digest
    return json.loads(gzip.decompress(raw))


def donor(panel, i):
    base = {"original": f"cl1813_repeat_land/{i//24}",
            "varied": "cl1820_context_reuse/varied-reset-0",
            "change": "cl1863_arc_choice/landing"}[panel]
    return Path("artifacts")/base/f"active-{i%24}.json.gz"


def components(x):
    """One orthogonal projection onto the common pitch direction."""
    pitch = x[:, 1:4]
    avg = pitch.mean(axis=1, keepdims=True)
    parts = np.column_stack((3*avg**2, ((pitch-avg)**2).sum(1), (x[:, [0, 4]]**2).sum(1)))
    np.testing.assert_allclose(parts.sum(1), (x*x).sum(1), atol=1.e-6)
    return parts


def energy(tape, start, cycle):
    """Identical clock, including quiet samples. Assign differences by last read."""
    at = np.array([t["i"] for t in tape])
    out = {}
    for channel in ("issued", "measured"):
        z = np.array([t[channel] for t in tape])
        parts = {}
        for k, name in ((1, "speed"), (3, "jerk")):
            split = components(np.diff(z, n=k, axis=0)*30**k)
            phase = (at[k:] >= start).astype(int) + (at[k:] >= cycle).astype(int)
            parts[name] = [dict(n=int(sum(phase == j)), sumsq=split[phase == j].sum(0).tolist())
                           for j in range(3)]
        out[channel] = parts
    return out


def view(film, summary, entry, cycle, length):
    trace = film["trace"]
    assert film["contacts"] == summary["contacts"]
    contacts = film["contacts"][1:]
    stop = next((t["obs"]["now"] for t in trace if t["stopped"]), None)
    def count(*args):
        return next((j for j, c in enumerate(contacts) if grade(c, stop, *args) != "pass"), len(contacts))
    assert count() == summary["n"] == summary["phases"][6]
    assert count(.050) == summary["high"] == summary["high_phases"][6]
    assert count(.045, False) == summary["rises"]
    out = {k: summary[k] for k in ("n", "high", "rises", "floor", "strong", "phases", "high_phases")}
    out.update(stop=stop, contacts=contacts, failure=grade(contacts[count()] if count()<len(contacts) else None, stop))
    if entry is None:
        return out
    begin = next(j for j, t in enumerate(trace) if t["started"])-1
    out["energy"] = energy(trace[begin:begin+length], entry, cycle)
    if len(contacts) < 2:
        return out
    when = contacts[1]["time"]*30
    k = max(j for j, t in enumerate(trace) if t["i"] <= when+1.e-9)
    t = trace[k]
    q = np.array([x["issued"][1:4] for x in trace])/STEP
    lower = np.maximum(0, np.array(film["prefix"]["origin"][1:4])/STEP) - 34
    window = q[entry+15:k+1] - lower
    assert window.min() >= -1.e-8
    out.update(reserve=window.min(0).tolist(), before=t["i"])
    for field in ("issued", "measured"):
        z = np.array([x[field][1:4] for x in trace])/STEP
        out[field] = np.diff(z[k-2:k+3], axis=0).tolist()
    if t.get("discovery"):
        phase = t["discovery"]["phase"]
        next_d = trace[k+1].get("discovery")
        if next_d:
            out["phase"] = phase + (next_d["phase"]-phase)*(when-t["i"])
    return out


def record(r, locks, pins):
    panel, i, entry = r["panel"], r["i"], r["entry"]
    if panel == "repeat":
        from .entry_repeat import path
        left, right = path(i, "landing"), path(i, "join")
    else:
        left = donor(panel, i)
        right = SOURCE.parent/f"{panel}-{i//24}"/f"active-{i%24}.json.gz"
    a, = read(left, locks, pins)
    b = a if entry is None else read(right, locks, pins)[0]
    assert a["seed"] == b["seed"] == r["seed"]
    for x, y in zip(a["trace"], b["trace"], strict=True):
        assert x["obs"] == y["obs"] and x["encoder"] == y["encoder"]
        if x["issued"] != y["issued"]:
            assert x["i"] == r["first"]
            break
    else:
        assert r["first"] is None
    signals = forecasts(b["trace"])
    assert signals.get("entry", {}).get("read") == entry
    cycle = signals.get("entry", {}).get("cycle")
    length = (r["landing"]["matched"] or {}).get("length")
    assert length == (r["join"]["matched"] or {}).get("length")
    data = {k: view(f, r[k], entry, cycle, length) for k, f in zip(ROLES, (a, b), strict=True)}
    na, nb = [data[k]["n"] for k in ROLES]
    group = ("lost" if na>=2>nb else "long" if na<4<=nb else
             "retained" if min(na, nb)>=2 else "common" if max(na, nb)<2 else "other")
    out = dict(seed=r["seed"], panel=panel, i=i, entry=entry, first=r["first"], signals=signals,
               group=group, delta=nb-na, **data)
    if na != nb:
        smaller = data["landing" if na < nb else "join"]
        out.update(split=min(na, nb)+1, cause=smaller["failure"])
    return out


def summary(values):
    v = [x for x in values if x is not None]
    return dict(n=len(v), mean=mean(v), median=median(v), low=min(v), high=max(v)) if v else dict(n=0)


def opportunity(r, role="join"):
    c = r[role]["contacts"]
    return c[1]["time"]*30 if len(c) >= 2 else None


def warning(rows, stage, method):
    subset, alerts, targets = [], [], []
    error, when, actual, paired = [], [], [], []
    for r in rows:
        observed = opportunity(r)
        if observed is None:
            targets.append(r["seed"])
        s = r["signals"].get(stage)
        if not s:
            continue
        if method in ("late", "early"):
            if s["delay"] is None:
                continue
            alert = (1 if method == "late" else -1)*s["delay"] > .5
        else:
            if method not in s["drift"]:
                continue
            projection = abs(s["drift"][method])
            alert = projection >= 60
            if observed is not None:
                error.append(abs(projection - 1000*r["join"]["contacts"][1]["radius"]))
        subset.append(r["seed"])
        if alert:
            alerts.append(r)
            if observed is None:
                when.append(s["cycle"]-s["read"])
                if opportunity(r, "landing") is not None:
                    paired.append(opportunity(r, "landing")-s["read"])
            else:
                actual.append(observed-s["read"])
    enough = []
    for r in alerts:
        lead = opportunity(r)
        if lead is None:
            lead = opportunity(r, "landing")
        if lead is not None and lead-r["signals"][stage]["read"] >= 3:
            enough.append(r)
    return dict(n=len(rows), available=len(subset), absent=len(targets), flags=[r["seed"] for r in alerts],
                true=sum(r["seed"] in targets for r in alerts),
                false=sum(r["seed"] not in targets for r in alerts),
                groups=Counter(r["group"] for r in alerts),
                gains=sum(r["delta"] > 0 for r in alerts),
                lost_with_lead=sum(r["group"] == "lost" for r in enough),
                projected_if_absent=summary(when), actual_if_present=summary(actual),
                landing_if_absent=summary(paired), radial_error=summary(error))


def passed(w):
    a, b, c = (w[m] for m in ("forward", "still", "reverse"))
    n, m = a["absent"], a["n"]-a["absent"]
    return (min(n,m) >= 4 and a["true"] >= .75*n and a["false"] <= .25*m
            and a["true"] > max(b["true"], c["true"])
            and a["projected_if_absent"]["median"] >= 3 and a["groups"]["long"] <= 1)


def movement(rows, channel):
    out = {}
    for role in ROLES:
        cases = [r[role]["energy"][channel] for r in rows]
        metrics = {}
        for kind in ("speed", "jerk"):
            total = np.sum([[s["sumsq"] for s in x[kind]] for x in cases], axis=0)
            n = sum(t["n"] for x in cases for t in x[kind])
            metrics[kind] = float(np.sqrt(total.sum()/n))
            if kind == "jerk":
                metrics["parts"] = total.tolist()
        metrics["normalized"] = metrics["jerk"]/metrics["speed"]
        out[role] = metrics
    delta = np.array(out["join"]["parts"])-np.array(out["landing"]["parts"])
    out["excess"] = delta.tolist()
    out["shares"] = (delta/delta.sum()).tolist() if delta.sum() else None
    return out


def comparison(entered):
    both = [r for r in entered if opportunity(r) and opportunity(r, "landing")]
    def speed(r, role):
        return 1000*r[role]["contacts"][1]["speed"]

    out = {}
    for group in ("all", "long", "lost", "retained", "common"):
        subset = [r for r in both if group == "all" or r["group"] == group]
        values = dict(n=len(subset), slower=sum(speed(r,"join") < speed(r,"landing") for r in subset))
        if subset:
            for role in ROLES:
                rates = {channel: [mean(mean(r[role][channel][i]) for r in subset) for i in (1, 2)]
                         for channel in ("issued", "measured")}
                values[role] = dict(speed=mean(speed(r,role) for r in subset), **rates)
        out[group] = values
    return out


def report(rows):
    entered = [r for r in rows if r["entry"] is not None]
    signals = {}
    for stage in ("entry", "revision"):
        b = {method: warning(entered, stage, method)
             for method in ("forward", "still", "reverse", "late", "early")}
        cases = [(r["signals"][stage], opportunity(r)) for r in entered
                 if stage in r["signals"] and r["signals"][stage]["due"] is not None and opportunity(r)]
        b["errors"] = {key: summary(abs(s[key]-t) for s, t in cases) for key in ("due", "cycle")}
        signals[stage] = b
    roles = {}
    for k in ROLES:
        n = [r[k]["n"] for r in rows]
        roles[k] = dict(**{v: sum(r[k][v] for r in rows) for v in ("n", "rises", "floor", "high", "strong")},
                        through=[sum(x >= t for x in n) for t in range(1,9)])
    groups = Counter(r["group"] for r in entered)
    assert all(r["join"]["contacts"][0] == r["landing"]["contacts"][0] for r in entered)
    assert all(s["read"] < opportunity(r) for r in entered if opportunity(r) for s in r["signals"].values())
    timing = {t: (b["late"]["lost_with_lead"] >= .75*groups["lost"]
                  and b["late"]["groups"]["long"] <= .25*groups["long"]) for t,b in signals.items()}
    return dict(n=len(rows), entries=len(entered), inactive=sum(r["inactive"] for r in rows),
                groups=groups, roles=roles, second=comparison(entered), forecasts=signals, timing_passes=timing,
                lateral_passes=passed(signals["revision"]),
                earlier=sum(r["join"]["contacts"][0]["time"]*30 <= r["first"] for r in entered),
                gains=Counter(r["cause"] for r in rows if r["delta"]>0),
                losses=Counter(r["cause"] for r in rows if r["delta"]<0),
                motion={k: movement(entered, k) for k in ("issued", "measured")})


def main():
    start = process_time()
    pins = {}
    for path, digest in LOCKS.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
        pins[str(path)] = digest
    results = {}
    for name, path, n in (("development", SOURCE, 96), ("replication", REPEAT, 24)):
        data = json.loads(gzip.decompress(path.read_bytes()))
        assert len(data["rows"]) == n and len(data["holds"]) == 4
        rows = []
        for r in data["rows"]:
            if name == "replication":
                r["panel"] = "repeat"
            rec = record(r, data["pins"], pins)
            rec["inactive"] = r["landing"]["motion"] is None
            rows.append(rec)
        assert len({r["seed"] for r in rows}) == n
        results[name] = dict(rows=rows, summary=report(rows))
    for path in ["return_phase.py", "entry_repeat.py", "cycle_reserve_play.cjs", "bounce_discovery_play.cjs",
                 "drive_loop.cpp", "cycle_entry_score.py", "opening_margin.py"]:
        src = Path("scripts/continual")/path
        pins[str(src)] = sha256(src.read_bytes()).hexdigest()
    (ROOT/"pins.json").write_text(json.dumps(pins, sort_keys=True, indent=2)+"\n")
    (ROOT/"results.json.gz").write_bytes(gzip.compress(json.dumps(results, allow_nan=False).encode(), mtime=0))
    (ROOT/"summary.json").write_text(json.dumps({k: t["summary"] for k,t in results.items()}, indent=2)+"\n")
    print(f"{len(pins)} files, {process_time()-start:.3f} CPU seconds excluding import")


if __name__ == "__main__":
    main()

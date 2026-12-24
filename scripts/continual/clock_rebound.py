"""CL846. Matched closed-command holds after the CL844 timing intervention."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
from time import process_time

import numpy as np

from . import motion_quality as motion

ROOT = Path("artifacts/cl846_clock_rebound")
SCRIPT = Path("scripts/continual/clock_rebound.cjs")
PANELS = dict(body="cl834_crossed_desk", constant="cl843_clock_ceiling",
              local="cl844_ready_clock", carry="cl844_ready_clock")
ASSIGNED = {-1:"minus", 0:"quiet", 1:"plus"}


def stats(q):
    # Amount outside the span of this joint's initial and final readings,
    # irrespective of approach direction or reference calibration.
    high = q.max(0) - np.maximum(q[0], q[-1])
    low = np.minimum(q[0], q[-1]) - q.min(0)
    excursion = np.maximum(high, low)
    m = motion.score(np.arange(len(q))/30, q, motion.AXES)
    arm = m["arm"]
    return dict(path=arm["path_deg"], excursion=float(max(excursion)),
                axis=motion.AXES[excursion.argmax()], turns=[m[k]["reversals"] for k in motion.AXES],
                reversals=arm["reversals"], speed=arm["speed"], jerk=arm["jerk_per_speed"])


def phases(q, last, stop):
    return dict(driven=stats(q[last-6:last+1]), before=stats(q[stop-6:stop+1]),
                last=stats(q[last:last+16]), early=stats(q[stop:stop+7]),
                late=stats(q[stop+6:stop+16]), full=stats(q[stop:stop+16]))


def audit(r, engine):
    trace = r["trace"]
    raw = r["prefix"]["prep"] + trace
    u = np.asarray([t["issued"] for t in raw])
    start = next((i for i,t in enumerate(raw) if t.get("started")), None)
    stop = next((i for i,t in enumerate(raw) if t.get("stopped")), None)
    status = "wait" if r["level"] is None else "miss" if start is None else "active" if stop is None else "hold"
    row = dict(seed=r["seed"], role=r["role"], status=status, sign=r["sign"], start=start)
    if status in ("wait", "miss"):
        assert start is None and np.all(u[-len(trace):] == u[-1])
    extend = max(0, stop+16-len(u)) if stop is not None else 0
    commands = np.pad(u, ((0, extend), (0, 0)), mode="edge")
    engine.stdin.write(json.dumps(commands.tolist())+"\n")
    engine.stdin.flush()
    replay = {k:np.asarray(v) for k,v in json.loads(engine.stdout.readline()).items()}
    assigned = ASSIGNED[r["sign"]]
    np.testing.assert_array_equal(replay[assigned][:len(raw)], [t["measured"] for t in raw])
    if stop is None:
        return row
    assert start is not None and np.all(u[stop-1:] == u[stop])
    last = int(np.flatnonzero(np.any(np.diff(u, axis=0), axis=1))[-1])+1
    assert start <= last < stop and len(commands) >= stop+16
    row.update(stop=stop, last=last, extension=extend, lead=stop-last,
               command=phases(commands, last, stop),
               motion={k:phases(q, last, stop) for k,q in replay.items()})
    return row


def describe(pairs):
    data = {}
    for key in ("path", "excursion", "reversals", "speed", "jerk"):
        vals = [(r[key],seed) for seed,r in pairs.items() if r[key] is not None]
        data[key] = dict(median=median(x for x,_ in vals), worst=list(max(vals))) if vals else None
    data["turns"] = np.sum([r["turns"] for r in pairs.values()], axis=0).tolist()
    return data


def comparison(a, b):
    x = [a[s]["excursion"]-b[s]["excursion"] for s in a]
    check = lambda d: (median(r["excursion"] for r in d.values()),
                       max(r["excursion"] for r in d.values()), sum(r["reversals"] for r in d.values()))
    med, worst, turns = check(a)
    ref, peak, total = check(b)
    return dict(lower=sum(z < -1e-8 for z in x), higher=sum(z > 1e-8 for z in x),
                lower_median=med < ref-1e-8, worst_ok=worst <= peak+1e-8, turns_ok=turns <= total)


def summarize(rows):
    held = {k:{r["seed"]:r for r in rows if r["role"]==k and r["status"]=="hold"} for k in PANELS}
    common = sorted(set.intersection(*(set(v) for v in held.values())))
    def group(role, source, phase):
        def pick(r):
            if source == "command":
                return r["command"]
            return r["motion"][ASSIGNED[r["sign"]] if source=="assigned" else source]
        return {s:pick(held[role][s])[phase] for s in common}
    scores = {}
    for source in ("command", "assigned", "quiet", "plus", "minus", "firstPlus", "firstMinus"):
        full = {role:group(role, source, "full") for role in PANELS}
        summary = {role:{p:describe(group(role, source, p)) for p in
                         ("driven", "before", "last", "early", "late", "full")} for role in PANELS}
        effects = {k:{ref:comparison(full[k], full[ref]) for ref in ("body","constant")}
                   for k in ("local","carry")}
        scores[source] = dict(summary=summary, effects=effects)
    return dict(common=common, eligible={k:sorted(v) for k,v in held.items()}, scores=scores)


def study():
    hashes = {}
    rows = []
    origins = {}
    with subprocess.Popen(["node", str(SCRIPT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as engine:
        for role, name in PANELS.items():
            root = ROOT.parent / name
            archive = json.loads((root/"results.json").read_text())["hashes"]
            prefix = "part" if role=="body" else role
            for i in range(6):
                path = root / f"{prefix}-{i}.json.gz"
                data = path.read_bytes()
                hashes[str(path)] = sha256(data).hexdigest()
                assert hashes[str(path)] == archive[str(path)]
                for r in json.loads(gzip.decompress(data)):
                    if r["role"] == role:
                        same = [r[k] for k in ("prefix","sign","level","angle","flex","mode")]
                        assert origins.setdefault(r["seed"],same) == same
                        rows.append(audit(r, engine))
    assert engine.returncode == 0
    assert len(origins) == 24 and len(rows) == len({(r["role"],r["seed"]) for r in rows}) == 96
    for p in (ROOT/"PROTOCOL.md", SCRIPT, SCRIPT.with_suffix(".py")):
        hashes[str(p)] = sha256(p.read_bytes()).hexdigest()
    return dict(hashes=hashes, rows=rows, **summarize(rows))


if __name__ == "__main__":
    start = process_time()
    result = study()
    (ROOT/"results.json").write_text(json.dumps(result, allow_nan=False, separators=(",",":"))+"\n")
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(result["common"], "Python CPU", process_time()-start, "child CPU", child.ru_utime+child.ru_stime)

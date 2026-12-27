"""CL1746. Compare fixed histories and latent motion without importing a simulator."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import motion_quality as motion

ROOT = Path("artifacts/cl1746_between_reads")
PATHS = ("base", "ahead", "behind", "cubic")
STRESS = ("native", "quiet", "opposite")
TICK = 360/4096


def actors(roster):
    return ("prior", "adapt", "clock", "both") + (("start",) if roster == "1737" else ())


def norm(x):
    return np.linalg.norm(x, axis=1)


def movement(q, rate):
    m = motion.score(np.arange(len(q))/rate, q, motion.AXES)
    return dict(speed=m["arm"]["speed"], jerk=m["arm"]["jerk_per_speed"],
                turns=[m[k]["reversals"] for k in motion.AXES],
                span=np.ptp(q, axis=0).round(7).tolist(),
                concurrent=m["arm"]["concurrent"])


def beyond(x):
    """Maximum displacement of any axis beyond its start-to-end range."""
    low, high = np.minimum(x[0], x[-1]), np.maximum(x[0], x[-1])
    return float(np.max(abs(x-np.clip(x, low, high))))


def hold(x):
    """Five hundred ms at 600 Hz. Count an unchanged pair only within that hold."""
    assert x.shape == (301, 8)
    q, face = x[:, :5], x[:, 5:]
    ticks = np.floor(q[::20]/TICK + .5)
    indices = 1+np.flatnonzero((ticks[1:13] == ticks[:12]).all(1))
    first = None
    if len(indices):
        j = int(indices[0])*20
        y = face[j:j+61]
        excursion = float(norm(y-y[0]).max())
        speed = float(norm(np.diff(y, axis=0)).max()*600)
        first = dict(at=j/600, excursion=excursion, speed=speed,
                     flag=bool(excursion > 1 or speed > 50))
    return dict(travel=float(norm(np.diff(q, axis=0)).sum()), overshoot=beyond(q),
                blade=float(norm(np.diff(face, axis=0)).sum()), beyond_mm=beyond(face),
                first=first)


def measure(x, ref, start, stop, expired):
    err = x-ref
    edge = 20*stop
    return dict(active=movement(x[20*start:edge+1, :5], 600),
                peak_deg=float(np.max(abs(err[:, :5]))),
                peak_mm=float(norm(err[:, 5:]).max()),
                read_mm=float(norm(err[::20, 5:]).max()),
                hold=hold(x[edge:edge+301]) if expired else None)


def stats(n, b):
    d = n-b
    return dict(total=int(n.sum()), first=int(n[::6].sum()),
                reached=[int((n >= k).sum()) for k in (1, 2, 3, 4, 8)],
                median=float(np.median(n)), lost=int(-d.clip(max=0).sum()),
                gained=int(d.clip(min=0).sum()), groups=n.reshape(4, 6).sum(1).tolist())


def grades(rows, stress, metric):
    values = np.array([[r["trials"][stress][path][metric] for path in PATHS]
                       for r in rows])
    assert values.shape == (24, 4, 13)
    nominal = values[:, :, 6]
    same = nominal[:, 0]
    floor = values.min(2)
    return dict(paths={p: stats(n, same) for p, n in zip(PATHS, nominal.T, strict=True)},
                timing=stats(floor[:, 0], same),
                monotone=stats(nominal[:, :3].min(1), same),
                both=stats(floor[:, :3].min(1), same), all=stats(floor.min(1), same),
                changed=int((np.ptp(nominal[:, :3], axis=1) > 0).sum()))


def progress(rows, stress, metric):
    def matrix(actor):
        return np.array([[r["trials"][stress][p][metric] for p in PATHS]
                         for r in rows if r["player"] == actor])

    a, b = matrix("prior"), matrix("both")
    seeds = np.array([r["seed"] for r in rows if r["player"] == "prior"])
    delta = (b-a)[:, :, 6]
    by_setup = delta.reshape(4, 6, 4).sum(1)
    lower = a[:, :3, 6].min(1)
    robust = b[:, :3, 6].min(1)
    # A gained power of ordinal k survives if every monotone path awards k
    # to the combined movement and withholds k from the original on this offer.
    gains = np.maximum(b[:, 0, 6]-a[:, 0, 6], 0)
    survive = np.maximum(robust-a[:, :3, 6].max(1), 0)
    assert np.all(survive <= gains)
    return dict(advantage=delta.sum(0).tolist(),
                drop_best=(by_setup.sum(0)-by_setup.max(0)).tolist(),
                gain=int(gains.sum()), survive=int(survive.sum()),
                affected=seeds[gains > survive].tolist(),
                lost=int(-delta[:, 0].clip(max=0).sum()),
                monotone_delta=int((robust-lower).sum()))


def median(values):
    x = [v for v in values if v is not None]
    return float(np.median(x)) if x else None


def active(rows):
    return dict(speed=median(m["speed"] for m in rows), jerk=median(m["jerk"] for m in rows),
                concurrent=median(m["concurrent"] for m in rows),
                turns=np.sum([m["turns"] for m in rows], axis=0).tolist(),
                span=np.max([m["span"] for m in rows], axis=0).tolist())


def motion_summary(rows):
    cases = [r for r in rows if r["motion"]]
    result = dict(n=len(cases), extended=sum(r["extra"] > 0 for r in cases),
                  sampled=active([r["sampled"] for r in cases]),
                  issued=active([r["issued"] for r in cases]))
    flags = []
    for path in PATHS:
        data = [r["motion"][path] for r in cases]
        ends = [m["hold"] for m in data if m["hold"]]
        pairs = [e["first"] for e in ends if e["first"]]
        flags.append([b["flag"] for b in pairs])
        fields = {k: [median(e[k] for e in ends), max(e[k] for e in ends)]
                  for k in ("travel", "overshoot", "blade", "beyond_mm")}
        result[path] = dict(active=active([m["active"] for m in data]), ends=len(ends),
                            pairs=len(pairs), flags=sum(flags[-1]), **fields,
                            **{k: max(m[k] for m in data)
                               for k in ("peak_deg", "peak_mm", "read_mm")})
    result["changed_flags"] = int((np.any(flags, axis=0) != np.all(flags, axis=0)).sum())
    return result


def summarize(rows):
    output = {}
    for roster in ("1736", "1737"):
        block = [r for r in rows if r["roster"] == roster]
        groups = {name: [r for r in block if r["player"] == name] for name in actors(roster)}
        for cases in groups.values():
            assert [(r["group"], r["offer"]) for r in cases] == [
                (g, j) for g in range(4) for j in range(6)]
            assert [r["seed"] for r in cases] == [r["seed"] for r in groups["prior"]]
        scores = {}
        for stress in STRESS:
            scores[stress] = {}
            for field in ("hits", "high"):
                data = {k: grades(v, stress, field) for k, v in groups.items()}
                data["comparison"] = progress(block, stress, field)
                scores[stress][field] = data
        output[roster] = dict(grades=scores,
                              motion={k: motion_summary(v) for k, v in groups.items()})
    return output


if __name__ == "__main__":
    saved = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    summary = summarize(saved["rows"])
    assert summary == saved["summary"]
    for roster, reports in summary.items():
        for stress, fields in reports["grades"].items():
            for field, values in fields.items():
                print(roster, stress, field, values["comparison"])

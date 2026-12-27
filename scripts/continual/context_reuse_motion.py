"""CL1820. Compare both active trajectories over exactly the same camera reads."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pitch_bridge_audit as audit
from .context_reuse_results import ROOT, motor


def marks(row):
    trace = row["trace"]
    stop = next((t["obs"]["now"] for t in trace if t["stopped"]), float("inf"))
    origin = np.array(row["prefix"]["origin"][1:4])/motor.STEP
    out = []
    for c in row["contacts"][:3]:
        if c["time"] >= stop:
            break
        t = next(t for t in reversed(trace) if t["obs"]["now"] < c["time"])
        p = np.array(t["issued"][1:4])/motor.STEP
        reserve = 34.-np.maximum(abs(p), abs(p-origin))
        assert reserve.min() >= 0
        out.append(dict(time=c["time"]*1000., speed=c["speed"]*1000., rise=c["rise"]*1000.,
                        reserve=reserve.min(), command=p))
    return out


def motion(row, window):
    out = audit.movement(row, window)
    if out:
        for k, record in out.items():
            a = np.array([t[k] for t in row["trace"][min(window)-1:max(window)+1]])
            by_axis = []
            for v in (30.*np.diff(a, axis=0)).T:
                active = np.flatnonzero(abs(v) > audit.motion.THRESHOLD)
                turns = active[1:][np.diff(np.sign(v[active])) != 0]
                by_axis.append(int((np.diff(turns) <= 3).sum()))
            assert sum(by_axis) == record["fast"]
            record["axes"] = by_axis
    return out


def summary(rows):
    contacts = []
    for j in range(3):
        pairs = [r for r in rows if min(map(len, r["marks"])) > j]
        if not pairs:
            break
        item = dict(count=len(pairs))
        for k in ("time", "speed", "rise", "reserve"):
            y = np.array([[p[j][k] for p in r["marks"]] for r in pairs])
            d = y[:, 1]-y[:, 0]
            item[k] = dict(mean=y.mean(0), median=np.median(y, axis=0), up=int((d > 1.e-6).sum()),
                           down=int((d < -1.e-6).sum()))
        contacts.append(item)
    values = {}
    for k in ("measured", "issued"):
        active = [[a[k] for a in r["motion"]] for r in rows if r["motion"][0]]
        if active:
            def field(name):
                return np.array([[side[name] for side in pair] for pair in active])
            values[k] = dict(n=len(active), seconds=field("seconds").sum(0), speed=field("speed").mean(0),
                             jerk=field("jerk_per_speed").mean(0), rapid=field("axes").sum(0),
                             path=field("path_deg").sum(0))
    return dict(n=len(rows), encounters=contacts, **values)


def plot(data):
    """Two differences per selected offer. Missing contacts stay visibly absent."""
    rows = [(name, r) for name, panel in data.items() for r in panel["rows"] if r["selected"]]
    height = 170+22*len(rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="930" height="{height}">',
           '<rect width="100%" height="100%" fill="#fbfaf6"/>',
           '<g font-family="system-ui, sans-serif" fill="#163344">']
    def label(x, y, text, size=13, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{text}</text>')
    label(28, 33, "What changed when memory chose different joint feedback?", 21)
    label(28, 57, "Difference from reset on each simulated drop. Missing contacts before expiry have no dot.", 14)
    colors = ("#0d837b", "#bc5425")
    for x, col, title in zip((34, 230), colors, ("First eligible contact", "Next contact")):
        svg.append(f'<circle cx="{x}" cy="80" r="4" fill="{col}"/>')
        label(x+10, 85, title)
    label(28, 113, "Drop")
    for k, x, title, floor in (("speed", 355, "Paddle speed (mm/s)", 100), ("rise", 720, "Ball rise (mm)", 10)):
        label(x, 100, title, 15, "middle")
        diffs = [[b[k]-a[k] for a, b in zip(r["marks"][0][1:], r["marks"][1][1:])] for _, r in rows]
        scale = max(floor, floor*np.ceil(max(abs(v) for d in diffs for v in d)/floor))
        for j in (-1, 0, 1):
            a = x+j*150
            label(a, 120, f"{j*scale:+.0f}" if j else "0", 12, "middle")
            svg.append(f'<path d="M{a},126 V{height-22}" stroke="#a4b7bc"/>')
        for i, ((panel, r), d) in enumerate(zip(rows, diffs)):
            y = i*22+142
            if k == "speed":
                label(28, y+4, str(r["seed"]))
                label(97, y+4, "new" if panel == "varied" else "earlier", 12)
            xs = [x+v*150/scale for v in d]
            if len(xs) == 2:
                svg.append(f'<path d="M{xs[0]},{y} H{xs[1]}" stroke="#9caeb4" stroke-width="2"/>')
            for a, col in zip(xs, colors):
                svg.append(f'<circle cx="{a}" cy="{y}" r="4" fill="{col}"/>')
    svg.append("</g></svg>")
    return "\n".join(svg)


def main():
    start = process_time()
    inputs = [ROOT/"results.json.gz", ROOT/"MOTION.md", Path(__file__), Path(audit.__file__),
              Path(audit.motion.__file__), Path(motor.__file__)]
    results = json.loads(gzip.decompress(inputs[0].read_bytes()))
    data = {}
    for name in ("original", "varied"):
        rows = []
        for i, item in enumerate(results[name]["log"]):
            role = item["choice"]["carry"]["action"]
            records = []
            for which in ("reset", role):
                root = ROOT/f"{name}-{which}-{i//24}"
                if name == "original" and which == "reset":
                    root = ROOT.parent/"cl1813_repeat_land"/str(i//24)
                p = root/f"active-{i%24}.json.gz"
                inputs.append(p)
                r, = json.loads(gzip.decompress(p.read_bytes()))
                assert r["seed"] == item["seed"]
                records.append(r)
            window = set.intersection(*(audit.interval(r) for r in records))
            rows.append(dict(seed=item["seed"], selected=role != "reset",
                             marks=[marks(r) for r in records], motion=[motion(r, window) for r in records]))
        data[name] = dict(rows=rows, all=summary(rows), selected=summary([r for r in rows if r["selected"]]))
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in set(inputs)}
    (ROOT/"encounters.svg").write_text(plot(data))
    raw = json.dumps(dict(data, pins=pins, cpu=process_time()-start), allow_nan=False,
                     default=lambda x:x.tolist()).encode()
    with (ROOT/"motion.json.gz").open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()

"""CL1465. Offline timing of unchanged optical batches. No motor or gate interface."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import groupby
import json
from math import ceil, isfinite, pi, sin
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import process_time

from . import return_spot


DATA = Path("artifacts")
ROOT = DATA / "cl1465_first_clearance"
REAL = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/"
POS = ("drop", "retreat", "nudge", "occluded")
STEP = 1000 / 30
EPS = 1e-7
CLOCKS = ("read", "receipt", "close", "poll")
CUES = ("motion", "outline")


def batch_clock(read, side, wrist):
    """Times in ms. Observe deliveries, never the time of the next image.

    'receipt' is hindsight, 'close' uses only arrivals so far. At a delivery,
    check if *both* latest receipts preclude any further delivery to this
    batch under the simulator's spacing limit. No future frame is needed.
    """
    if not all(isfinite(t) for t in (read, side, wrist)) or max(side, wrist) > read+EPS:
        raise ValueError("Unavailable image")
    received = max(side, wrist)
    ready = min(side, wrist) + 32 > read + EPS
    close = received if ready else read
    poll = read - STEP/2 if close <= read - STEP/2 else read
    return dict(read=read, receipt=received, close=close, poll=poll)


def replay_queue(frames, events, delay):
    """Check closure against independent full deliveries through every side read."""
    arrivals = [(d["gate"]["stamp"]*1000+delay, "side") for d in frames]
    arrivals += [(w["stamp"]*1000+1, "wrist") for w in events]
    latest, first = {}, {}
    for t, name in sorted(arrivals):
        if name in latest and t-latest[name] < 32-EPS:
            raise ValueError("Spacing assumption violated")
        latest[name] = t
        tick = ceil((t-EPS)/STEP)
        if len(latest) == 2 and min(latest.values())+32 > tick*STEP+EPS:
            first.setdefault(tick, t)
    used = 0
    for now, batch in groupby(frames, lambda d: d["gate"]["read"]):
        rows = list(batch)
        past = [w for w in events if w["stamp"]+.001 <= now+1e-10]
        assert all(d["wrist"] == (past[-1] if past else None) for d in rows)
        if not past:
            continue
        t = now*1000
        clocks = batch_clock(t, rows[-1]["gate"]["stamp"]*1000+delay, past[-1]["stamp"]*1000+1)
        assert abs(first.get(round(t/STEP), t)-clocks["close"]) < EPS
        used += 1
    return used


def cues(series):
    """Frame stamp, consuming read, gap and size in held radii, wrist present.

    A cue is an observed shape or displacement only. It has no permission effect.
    """
    history = []
    found = dict.fromkeys(CUES)
    details = []
    for t, read, gap, size, wrist in series:
        if (not all(isfinite(v) for v in (t, read, gap, size) if v is not None)
                or t > read or (history and (t <= history[-1][0] or read < history[-1][1]))):
            raise ValueError("Invalid camera history")
        history = [item for item in history if t-item[0] <= 100+EPS]
        down = speed = None
        if gap is not None and history and history[-1][2] is not None:
            dt = t-history[-1][0]
            if 12 < dt <= 85:
                down = max(h[2] for h in history if h[2] is not None)-gap
                speed = 20*(history[-1][2]-gap)/dt
                if wrist and down > .6 and .28 < speed < 3.5:
                    if found["motion"] is None:
                        found["motion"] = read
                    if size is not None and down-max(1, size) > .45 and found["outline"] is None:
                        found["outline"] = read
        details.append(dict(read=read, stamp=t, wrist=wrist, gap=gap, size=size, down=down, speed=speed))
        history.append((t, read, gap))
    return found, details


def sim_series(frames):
    sizes = []
    for d in frames:
        b, f, w, gate = d["ball"], d["face"], d["wrist"], d["gate"]
        if len(sizes) < 5:
            if b and f:
                sizes.append(b[2])
            else:
                sizes.clear()
        gap = ratio = None
        if len(sizes) == 5 and b and f:
            r = median(sizes)
            gap, ratio = (f[1]-b[1])/r, b[2]/r
        yield gate["stamp"]*1000, gate["read"]*1000, gap, ratio, bool(w and w["ball"])


def describe(values):
    v = [x for x in values if x is not None]
    return dict(n=len(v), median=median(v) if v else None, low=min(v, default=None),
                high=max(v, default=None), positive=sum(x > EPS for x in v))


def lift_at(samples, when):
    """Linear interpolation only between observed encoder-derived heights."""
    for (t, z), (u, y) in zip(samples, samples[1:]):
        if t <= when <= u:
            return z+(y-z)*(when-t)/(u-t)
    return None


def sustained(samples, level):
    for (t, z), (u, y) in zip(samples, samples[1:]):
        if min(z, y) >= level:
            return dict(start=t, confirmed=u)
    return None


def wobble(frames):
    series = list(sim_series(frames))
    counts = {}
    for frequency in (4, 8):
        for size in (.25, .5, 1):
            def shifted(phase):
                for t, read, gap, ratio, wrist in series:
                    change = size*sin(2*pi*(frequency*t/1000+phase/4))
                    yield t, read, None if gap is None else gap+change, ratio, wrist
            four = [cues(shifted(p))[0] for p in range(4)]
            counts[f"{frequency}Hz_{size}r"] = {k:sum(r[k] is not None for r in four) for k in CUES}
    return counts


def recorded(archive, pins, delay):
    def read(name):
        path = REAL+name+".csv"
        raw = subprocess.check_output(["git", "show", path])
        pins[path] = sha256(raw).hexdigest()
        assert pins[path] == archive["sources"][path]
        return list(csv.DictReader(raw.decode().splitlines()))

    optics, joints = read("optical"), read("readings")
    rows = []
    for old in archive["desk"]:
        key = str(old["id"])
        series = []
        detector = return_spot.Drop(return_spot.History())
        for f in optics:
            if f["id"] != key:
                continue
            stamp, now, gap, dx, size = [float(f[c]) if f[c] else None for c in
                        ("frame_ms", "read_ms", "gap_r", "dx_r", "ball_radius_ratio")]
            series.append((stamp, now, gap, size, f["wrist"] == "1"))
            detector.observe(now, stamp, gap, dx)
        low = detector.result["first_ms"]
        assert low == old["lows"]["first"]["stamp"]
        found, details = cues(series)
        prefix = [d for d in details if d["read"] <= 0]
        assert sum(d["read"] == 0 for d in prefix) == 1
        age = -prefix[-1]["stamp"]
        samples = [(float(r["read_ms"]), float(r["lift_mm"])) for r in joints if r["id"] == key]
        assert all(a[0] < b[0] for a, b in zip(samples, samples[1:]))
        j = next(r for r in joints if r["id"] == key)
        ack = sum(float(j[c]) for c in ("sense_ms", "choose_ms", "convert_ms", "ack_ms"))
        assert float(j["read_ms"]) == 0 and j["wrote"] == "1" and abs(ack-old["first_ack"]) < EPS
        rows.append(dict(id=key, prefix=prefix, ack=ack, low=low, onset=old["onset"]["start"],
                         five={str(h):sustained(samples,h) for h in (.5,1,2)},
                         lift_mm={str(lag):lift_at(samples,low-lag) for lag in (20,40,60)},
                         confirmed=old["onset"]["confirmed"], **found,
                         gain=dict(read=0., stamp=age, fitted=age-delay, nine=age-9)))
    assert len(rows) == 8
    summary = dict(gain={k:describe(r["gain"][k] for r in rows) for k in rows[0]["gain"]},
                   cues={k:describe(r[k] for r in rows) for k in CUES},
                   ack=describe(r["ack"] for r in rows), onset=describe(r["onset"] for r in rows))
    for lag in (20, 40, 60):
        full = {}
        for h in ("0.5", "1", "2"):
            valid = [r for r in rows if r["five"][h] is not None]
            full[h] = dict(onset=describe(r["five"][h]["start"] for r in valid),
                           margin=describe(r["low"]-lag-r["five"][h]["start"] for r in valid),
                           confirmation=describe(r["low"]-lag-r["five"][h]["confirmed"] for r in valid),
                           fitted=describe(r["low"]-lag-r["five"][h]["start"]+r["gain"]["fitted"]
                                           for r in valid),
                           motion=describe(r["low"]-lag-r["five"][h]["start"]-r["motion"]
                                           for r in valid if r["motion"] is not None))
        summary[str(lag)] = dict(
            lead=describe(r["low"]-lag for r in rows),
            five=full, lift_mm=describe(r["lift_mm"][str(lag)] for r in rows),
            motion_margin=describe(r["low"]-lag-r["onset"]-r["motion"]
                                   for r in rows if r["motion"] is not None),
            margin={k:describe(r["low"]-lag-r["onset"]+r["gain"][k] for r in rows)
                    for k in rows[0]["gain"]},
            confirmation=describe(r["low"]-lag-r["confirmed"] for r in rows),
            cues={k:describe(r["low"]-lag-r[k] for r in rows if r[k] is not None) for k in CUES})
    return dict(rows=rows, summary=summary)


def evaluate(item, at, delay, events=None, group=None):
    """Use archived final decisions. Gate internals and labels are grading data."""
    play = "detections" in item
    frames = item["detections" if play else "frames"]
    kind = ("drop" if item["level"] else "carry") if play else item["kind"]
    deadline = (item["contacts"][0]["time"] if item["contacts"] else None) if play else item["deadline"]
    evidence = next((d["gate"]["read"]*1000 for d in frames if d["gate"]["evidence"]), None)
    clear = next((d for d in frames if d["gate"]["allowed"]), None)
    cue, _ = cues(sim_series(frames))
    result = dict(seed=item["seed"], kind=kind, group=group, offer=item.get("offer"),
                  deadline=deadline*1000 if kind in POS and deadline is not None else None,
                  evidence=evidence, clearance=clear["gate"]["read"]*1000 if clear else None,
                  verified_batches=replay_queue(frames, events, delay) if events is not None else 0,
                  **cue, **dict.fromkeys(CLOCKS))
    if at is not None:
        assert clear and clear["gate"]["verified"] and clear["gate"]["read"] == at
        assert clear["gate"]["evidence"] and clear["gate"]["clearance"] > .1
        batch = [d for d in frames if d["gate"]["read"] == at]
        assert all(d["wrist"] == clear["wrist"] for d in batch)
        stamps = [b["gate"]["stamp"]*1000 for b in batch]
        assert all(at*1000-STEP < t+delay <= at*1000+EPS for t in stamps)
        result.update(batch_clock(at*1000, max(stamps)+delay, clear["wrist"]["stamp"]*1000+1))
        result.update(down=clear["gate"]["departure"], paired=len(batch))
    if kind == "still":
        result["wobble"] = wobble(frames)
    return result


def summary(rows):
    drops = [r for r in rows if r["kind"] in POS]
    negatives = [r for r in rows if r["kind"] not in POS]
    scores = dict(drops=len(drops), negatives=len(negatives),
                  checked_batches=sum(r["verified_batches"] for r in rows))
    still = [r["wobble"] for r in rows if r["kind"] == "still"]
    if still:
        scores["wobble"] = {key:{k:sum(r[key][k] for r in still) for k in CUES}
                            for key in still[0]}
    for k in (*CLOCKS, "evidence", "clearance", *CUES):
        marked = [r for r in drops if r[k] is not None]
        paired = [r for r in marked if r["read"] is not None]
        lead = [r["deadline"] - r[k] for r in marked if r["deadline"] is not None]
        bad = [r for r in negatives if r[k] is not None]
        scores[k] = dict(seen=len(marked), timely=sum(t > EPS for t in lead),
                         by67=sum(t >= 67 for t in lead), by_two=sum(t >= 2*STEP-EPS for t in lead),
                         lead=describe(lead),
                         gain=describe(r["read"]-r[k] for r in paired),
                         lost=sum(r["read"] is not None and r[k] is None for r in drops),
                         late=sum(r["read"]+EPS < r[k] for r in paired),
                         matched=sum(abs(r["read"]-r[k]) < EPS for r in paired),
                         negative=dict(Counter(r["kind"] for r in bad)),
                         new_negative=sum(r["read"] is None for r in bad),
                         expedited=sum(r["read"] is not None and r[k]+EPS < r["read"] for r in bad))
    return scores


def main():
    start = process_time()
    pins = {}

    def load(path, expected=None):
        path = Path(path)
        raw = path.read_bytes()
        pins[str(path)] = sha256(raw).hexdigest()
        if expected is not None:
            if expected[str(path)] != pins[str(path)]:
                raise ValueError(f"Changed archive {path}")
        return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)

    for path in (Path(__file__), Path(return_spot.__file__), ROOT/"PROTOCOL.md",
                 Path("scripts/continual/separation.py"), Path("scripts/continual/host_delivery.py"),
                 Path("scripts/continual/identity_gap.py"), Path("scripts/continual/release_identity.py"),
                 Path("scripts/continual/descent_shape_score.py"), Path("scripts/continual/wrist_queue.py"),
                 Path("scripts/continual/opening_phase.py")):
        pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(path.read_bytes()).hexdigest()

    delay = load(DATA/"cl857_host_delivery/calibration.json")["cutoff_ms"]
    desk = recorded(load(DATA/"cl1432_opening_phase/results.json"), pins, delay)
    queue_root = DATA/"cl1423_wrist_queue"
    queue = load(queue_root/"results.json")
    earlier = load(DATA/"cl990_descent_shape/results.json")
    panels = {}
    for name, path in (("ordinary", "cl1420_as_placed"), ("slow", "cl1421_sparse_camera")):
        base = DATA/path
        source = load(base/"results.json")["pins"]
        rows = []
        for group in range(4):
            parts = load(base/f"vision/local/part-{group}.json.gz", source)
            assert len(parts) == 9
            wrists = load(base/f"wrist-{group}.json.gz", source) if name == "slow" else [None]*9
            for r, wrist in zip(parts, wrists, strict=True):
                at = next((d["gate"]["read"] for d in r["detections"] if d["gate"]["verified"]), None)
                assert at == next((p["obs"]["now"] for p in r["trace"] if p["started"]), None)
                if wrist:
                    ref = queue["play"][len(rows)]
                    assert wrist["seed"] == r["seed"] == ref["seed"] and at == ref["latest"]["at"]
                rows.append(evaluate(r, at, delay, wrist["events"] if wrist else None, group))
        assert sum(r["offer"] == 0 for r in rows) == 4
        panels[name] = rows
    for name, records, reference in (
            ("cl872", load(DATA/"cl872_local_contrast/panel.json.gz", earlier["pins"])["fresh"],
             earlier["panels"]["cl872"]),
            ("cl1423", [r for g in range(8)
                         for r in load(queue_root/f"part-{g}.json.gz", queue["pins"])], queue["challenge"])):
        originals = {r["seed"]: r for r in records if r["kind"] == "drop"}
        rows = []
        for r, ref in zip(records, reference, strict=True):
            assert all(r[k] == ref[k] for k in ("seed", "kind", "deadline"))
            if r["kind"] == "swap0":
                assert originals[r["seed"]]["frames"] == r["frames"]
                assert originals[r["seed"]]["digests"] == r["digests"]
                continue
            at = (ref["read"] if ref["combined"] else None) if name == "cl872" else ref["latest"]["at"]
            rows.append(evaluate(r, at, delay, r.get("events")))
        assert len(rows) == 112
        panels[name] = rows
    scores = {name:summary(rows) for name, rows in panels.items()}
    setup = {k:[summary([r for r in panels[k] if r["group"] == g]) for g in range(4)]
             for k in ("ordinary", "slow")}
    first = {k:summary([r for r in panels[k] if r["offer"] == 0]) for k in setup}
    result = dict(desk=desk, panels=panels, scores=scores, by_setup=setup, first=first, pins=pins,
                  units="ms unless noted", cpu=process_time()-start)
    print("Desk", desk["summary"])
    for name, s in scores.items():
        print(name, {k:(s[k]["seen"], s[k]["timely"], s[k]["by67"],
                        s[k]["lead"]["median"], s[k]["gain"]["median"],
                        sum(s[k]["negative"].values()), s[k]["expedited"]) for k in (*CLOCKS, "evidence", *CUES)})
    print("CPU", result["cpu"])
    if sys.argv[1:] == ["--verify"]:
        baseline = load(ROOT/"results.json")
        del pins[str(ROOT/"results.json")]
        assert {**result, "cpu":baseline["cpu"]} == baseline
        print("All clocks, decisions, counts and input hashes match")
        return
    if sys.argv[1:]:
        raise SystemExit("expected --verify or no arguments")
    with (ROOT/"results.json").open("x") as output:
        json.dump(result, output, allow_nan=False, indent=1)
        output.write("\n")


if __name__ == "__main__":
    main()

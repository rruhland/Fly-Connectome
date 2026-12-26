"""Offline review of side marks and encoder travel in a numeric Ready v3 record."""
import argparse
from hashlib import sha256
import json
from math import degrees, isfinite, tau
from pathlib import Path
from statistics import median

from .ready_evidence import describe, inspect

NOTICE = ("Offline diagnostic only. A visible ball does not establish valid tracking, "
          "departure, contact, a safe stop or permission for movement.")
ROOT = Path("artifacts/cl1484_ready_evidence")


def number(x):
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError("Expected a finite number")
    return float(x)


def pitch(row, key):
    if key not in row:
        return None
    axes = [number(row[key][i]) for i in (1, 2, 3)]
    if max(map(abs, axes)) > tau:
        raise ValueError("Expected joint angles in radians")
    return [degrees(x) for x in axes]


def travel(tape, cut):
    """Observed displacement after a loss. Do not bridge discontinuities."""
    start, q, _ = tape[cut]
    if q is None:
        return None
    peak = [0.] * 3
    changes = 0
    end = cut
    for j in range(cut, min(cut+4, len(tape))):
        now, current, issued = tape[j]
        if current is None or j > cut and not 16 <= now - tape[j-1][0] <= 55:
            break
        if j == 0 or issued is None or tape[j-1][2] is None or not 16 <= now - tape[j-1][0] <= 55:
            changes = None
        elif changes is not None:
            changes += int(issued != tape[j-1][2])
        peak = [max(m, abs(a-b)) for m, a, b in zip(peak, current, q, strict=True)]
        end = j
    return dict(intervals=end-cut, span_ms=round(tape[end][0]-start, 4),
                peak_abs_deg=[round(v, 6) for v in peak] if end > cut else None,
                changed_targets=changes)


def review(reads, tape):
    if not reads or [r[0] for r in reads] != [t[0] for t in tape]:
        raise ValueError("Missing completed exchanges")
    frames = [f for _, batch in reads for f in batch]
    known = bool(frames) and all(f["point"] is not None for f in frames)
    rows = inspect(reads)

    out = dict(completed=len(rows), frames=len(frames),
               missing_ball=sum(not f["ball"] for f in frames),
               missing_face=sum(not f["face"] for f in frames),
               first_low_r=rows[-1]["low"], point_flags=known)
    if not known:
        return dict(out, state="no recorded point flags")
    evidence = describe(rows)
    i = evidence["cut"]
    if i == len(rows):
        return dict(out, state="no loss in completed reads")
    row = rows[i]
    reason = ("no fresh frame" if row["stale"] else "ball missing" if not row["raw"]
              else "visible ball without reconstructed position")
    return dict(out, state=reason, first_ms=round(row["now"], 4), gap_r=row["gap"],
                observations=row["flags"], later_supported=evidence["restored"],
                motion=travel(tape, i))


def ready(data):
    """Only read relative detections and joint samples from completed exchanges."""
    if data.get("version") != 3 or data.get("summary", {}).get("demo"):
        raise ValueError("Expected a non-demo numeric Ready v3 file")
    if data["active"] is None:
        return dict(state="inactive")
    start = number(data["active"])
    records = {}
    tape = []
    last = None
    for e in data["exchanges"]:
        now = number(e["sampled"])
        if last is not None and now <= last:
            raise ValueError("Nonmonotone joint clock")
        last = now
        records[now] = []
        if now >= start:
            tape.append(((now-start)*1000, pitch(e, "q"), pitch(e, "issued")))
    sizes = []
    scale = previous = arrival = None
    for s, (face, ball, wrist) in zip(data["samples"], data["marks"], strict=True):
        now, stamp = number(s["sampled"]), number(s["stamp"])
        if stamp > now or previous is not None and (stamp <= previous or now < arrival):
            raise ValueError("Inconsistent frame order")
        previous, arrival = stamp, now
        if now not in records:
            continue  # Aborted reads supply no complete observation.
        if face is not None:
            u, v = map(number, face[:2])
            if not (0 <= u < 640 and 0 <= v < 480):
                raise ValueError("Invalid blade mark")
        if ball is not None:
            x, y, r = map(number, ball[:3])
            if not (0 <= x < 640 and 0 <= y < 480 and r > 0):
                raise ValueError("Invalid ball mark")
        paired = face is not None and ball is not None
        if now < start:
            if scale is None:
                if paired:
                    sizes.append(r)
                    if len(sizes) == 5:
                        scale = median(sizes)
                else:
                    sizes.clear()
            continue
        point = None if "point" not in s else s["point"] is not None
        if point:
            values = s["point"]
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError("Invalid position")
            tuple(map(number, values))
        records[now].append(dict(stamp=(stamp-start)*1000, point=point,
                                 ball=ball is not None, face=face is not None,
                                 wrist=wrist is not None,
                                 gap=(v-y)/scale if paired and scale else None))
    reads = [((now-start)*1000, frames) for now, frames in records.items() if now >= start]
    return dict(review(reads, tape), held_scale=scale is not None)


def examples():
    """Reproduce public, synthetic v3 and Desk checks without opening user files."""
    import csv
    import subprocess
    from .ready_evidence_score import DESK, desk_rows

    pins = {}
    def pin(key, raw):
        pins[str(key)] = sha256(raw).hexdigest()
        return raw

    for k in ("ready_evidence", "ready_evidence_review", "ready_evidence_score"):
        file = Path("scripts/continual") / (k+".py")
        pin(file, file.read_bytes())
    for file in (ROOT / "REVIEW.md", Path("tests/test_ready_evidence_review.py")):
        pin(file, file.read_bytes())
    assert pins[str(ROOT / "REVIEW.md")] == "7f87b574eccd6f6848e36638943f1d33f88257b7edfe9d12de5612594aeca4ec"
    demo = []
    for file in sorted(Path("artifacts/cl1300_ready_feedback/example").glob("*.json")):
        demo.append(ready(json.loads(pin(file, file.read_bytes()))))
    assert len(demo) == 2
    def load(name):
        key = DESK + name + ".csv"
        raw = pin(key, subprocess.check_output(["git", "show", key]))
        return list(csv.DictReader(raw.decode().splitlines()))
    frames, readings = load("optical"), load("readings")
    desk = {}
    for i in map(str, range(51, 59)):
        def axes(row, name):
            return [float(row[name + "_" + k + "_deg"]) for k in ("shoulder", "elbow", "wrist")]
        f, j = ([r for r in source if r["id"] == i] for source in (frames, readings))
        tape = [(float(r["read_ms"]), axes(r, "enc"), axes(r, "cmd")) for r in j]
        desk[i] = review(desk_rows(f, j), tape)
    return dict(pins=pins, synthetic=demo, desk=desk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    results = dict(records=[ready(json.loads(f.read_bytes())) for f in args.files]) if args.files else examples()
    print(json.dumps(dict(notice=NOTICE, **results), sort_keys=True, allow_nan=False, indent=2))

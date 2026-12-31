"""CL2029. Standalone read-only review of a single existing wait1 JSON copy.

Assumes independent evidence of a stationary face and camera and a free
release. The file alone cannot prove these conditions. No device interface.
"""
from __future__ import annotations

import argparse
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import mean

G = 9.81
TARGET = G * 8 / 60
NOTICE = ("Passive optical estimate only. Assumes a stationary blade and camera, "
          "a free vertical drop and unchanged impact response. No release, "
          "motion, safety or readiness decision.")


def require(ok):
    if not ok:
        raise ValueError("Expected a chronological numeric wait1 copy with valid camera clocks")


def vector(x, n):
    require(type(x) is list and len(x) == n)
    require(all(type(v) in (int, float) and abs(v) < 1e10 and isfinite(v) for v in x))
    return x


def optical(record):
    require(type(record) is dict and record.get("profile") == "wait1")
    require(not {"active", "exchanges", "version", "summary"}.intersection(record))
    x, y, radius = vector(record.get("blade"), 3)
    require(45 < radius < 178)
    scale = .076 / radius
    rows = record.get("rows")
    require(type(rows) is list and 0 < len(rows) <= 4096)
    marks, faces, wrist = [], [], {}
    last = read = -float("inf")
    for row in rows:
        require(type(row) is dict and "wrist" in row)
        stamp, sampled = vector([row.get("stamp"), row.get("sampled")], 2)
        require(last < stamp <= sampled and sampled >= read)
        last, read = stamp, sampled
        triplet = row.get("marks")
        require(type(triplet) is list and len(triplet) == 3)
        face, ball, other = triplet
        if face is not None:
            a, b = vector(face, 2)
            faces.append((stamp, hypot(x-a, y-b)*scale))
        if ball is not None:
            a, b, r = vector(ball, 3)
            require(r > 0)
            marks.append((stamp, (y-b)*scale, (a-x)*scale))
        if row["wrist"] is not None:
            wt, end = vector(row["wrist"], 2)
            require(wt <= end <= sampled and stamp-.065 < wt <= stamp+.050)
            _, b, r = vector(other, 3)
            require(r > 0)
            if wt in wrist:
                require(wrist[wt] == (end, other))
            wrist[wt] = end, other
        elif other is not None:
            require(vector(other, 3)[2] > 0)  # an undated mark supplies no timing
    return marks, faces, sorted((t, -p[1], p[2]) for t, (_, p) in wrist.items())


def segment(points, t0):
    """Subtract gravity from absolute side positions, then fit a line."""
    t = [stamp-t0 for stamp, _, _ in points]
    z = [p[1]+.5*G*dt*dt for p, dt in zip(points, t)]
    tm, zm = mean(t), mean(z)
    v = sum((dt-tm)*y for dt, y in zip(t, z))/sum((dt-tm)**2 for dt in t)
    b = zm-v*tm
    err = max(abs(y-v*dt-b) for dt, y in zip(t, z))
    return b, v, err


def turn(marks, i):
    t, z, x = marks[i]
    if not 0. < z < .070 or abs(x) > .040:
        return
    before, after = marks[i-3:i], marks[i+1:i+4]
    window = marks[i-3:i+4]
    if (max(a[1] for a in before)-z < .026 or max(a[1] for a in after)-z < .008
            or any(not .010 <= b[0]-a[0] <= .076 for a, b in zip(window, window[1:]))):
        return
    a, v, r = segment(before, t)
    b, w, s = segment(after, t)
    if w-v < .7 or max(r, s) > .004:
        return
    dt = (a-b)/(w-v)
    level = a+v*dt-G*dt*dt/2
    incoming, outgoing = -v+G*dt, w-G*dt
    if (abs(dt) > .028 or not .005 <= level <= .042
            or not before[-1][0] < t+dt < after[0][0]
            or incoming <= .50 or not .25 < outgoing/incoming < 1.):
        return
    return t+dt, incoming, outgoing, r+s+abs(dt)*.12


def wrist_turn(wrist, t):
    for stamp, z, r in wrist:
        if abs(stamp-t) > .055:
            continue
        left = [a for time, a, _ in wrist if .018 < stamp-time <= .131]
        right = [a for time, a, _ in wrist if .018 < time-stamp <= .131]
        if left and right and max(left)-z > .40*r and max(right)-z > .24*r:
            return True
    return False


def infer(u, w, s, t):
    """Interpolate vertical blade speed only if the target lies between observations."""
    fast, slow = (u+w)/2, (s+t)/2
    if not slow <= TARGET <= fast or fast-slow < .1 or u < s or w < t:
        return
    high, low = (u-w)/2, (s-t)/2
    d = low+(high-low)*(TARGET-slow)/(fast-slow)
    return dict(required_mm_s=1000*d, monotone_range_mm_s=[
        1000*max(0., s-TARGET, TARGET-w), 1000*min(u-TARGET, TARGET-t)])


def assess(record, *, require_wrist=True):
    marks, faces, wrist = optical(record)
    out = dict(status="insufficient descent", side_marks=len(marks), distinct_wrist=len(wrist))
    if "interval_fault" in record:
        return dict(out, status="timing interruption")
    candidates = []
    for i in range(3, len(marks)-3):
        a = turn(marks, i)
        if a is not None:
            if candidates and a[0]-candidates[-1][0] < .090:
                candidates[-1] = min(candidates[-1], a, key=lambda z: z[-1])
            else:
                candidates.append(a)
    for i, (first, u, w, _) in enumerate(candidates):
        if not 1.4 < u < 2.65 or not any(first-.31 < t < first and z > .125 for t,z,x in marks):
            continue
        out["status"] = "missing second turn"
        if i+1 >= len(candidates):
            return out
        second, s, v, _ = candidates[i+1]
        middle = .5*G*(second-first)
        if not .155 < second-first < .40 or max(abs(w-middle), abs(s-middle)) > .135:
            return dict(out, status="inconsistent flight")
        check = [d for t, d in faces if first-.13 <= t <= second+.13]
        if len(check) < 7 or max(check) > .005:
            return dict(out, status="blade unconfirmed")
        if require_wrist and not all(wrist_turn(wrist, t) for t in (first, second)):
            return dict(out, status="wrist unconfirmed")
        origin = record["rows"][0]["stamp"]
        out.update(turn_ms=[1000*(t-origin) for t in (first, second)],
                   opening_mm_s=1000*TARGET*(u-w)/(u+w),
                   incoming_m_s=[u, s], outgoing_m_s=[w, v])
        estimate = infer(u, w, s, v)
        if estimate is None:
            return dict(out, status="target unbracketed or nonmonotone")
        return dict(out, status="optical interpolation", **estimate)
    return out


def read(path):
    def unique(items):
        obj = dict(items)
        require(len(items) == len(obj))
        return obj
    require(path.is_file())
    with path.open("rb") as stream:
        raw = stream.read(16*1024**2+1)
    require(len(raw) <= 16*1024**2)
    return assess(json.loads(raw, object_pairs_hook=unique))


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("copy", type=Path, help="One previously saved numeric wait1 JSON copy")
    args = parser.parse_args()
    try:
        result = read(args.copy)
    except (OSError, ValueError, RecursionError, OverflowError):
        parser.error("Could not review the file. Supply an intact wait1 JSON copy.")
    print(json.dumps(dict(notice=NOTICE, **result), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

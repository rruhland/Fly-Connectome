"""CL1607. Read-only pitch comparison for ordered numeric Ready v3 drops."""
import argparse
from dataclasses import dataclass
import json
from math import ceil, cos, floor, radians, sin, tau
from pathlib import Path

import numpy as np

from . import receipt_identity, renew_stream
from .pitch_stream import frame, number

NOTICE = ("Offline pitch comparison only. Uses the logged release and actual past receipts. "
          "No device access, release detection, stop decision or safety assessment.")
COUNT = tau / 4096
# The pose used by CL701 in its *controller* frame. Encoder displacements
# are relative to the held reference. No measured device calibration here.
READY = tuple(round(x / COUNT) * COUNT for x in (-.49254, -.48437, .9769, -.73672))


def model_height(offset):
    """Vertical part of CL698's fitted kinematics, in metres at nominal roll."""
    s, e, w = (a + radians(b) for a, b in zip(READY[:3], offset, strict=True))
    a, b, c = -s, -s-e, -s-e-w
    r = READY[3]
    return (.03041567830563293*sin(a) + .11334558349107197*cos(a)
            + .13506672170056297*sin(b) + .004790601387238517*cos(b)
            + .23798157708761197*sin(c) + cos(c)*(.0014320736871123506
            - .0021658837034126267*sin(r) - .006287642849909767*cos(r)))


class Pitch(renew_stream.Attempt):
    """Keep the existing observer, first revision gate and motor weights."""
    def _update(self, now):
        previous, revised = self.approach, self.revised
        super()._update(now)
        if revised is not None or self.revised is None:
            return
        impact, incoming = previous
        k = min(range(len(self.history)), key=lambda i: abs(self.history[i][0]-impact))
        lo, a = self.history[k-1]
        hi, b = self.history[k+1]
        velocity = (model_height(b-self.origin)-model_height(a-self.origin))/(hi-lo)
        at, speed = self.clock.latest
        if velocity+incoming > .25:
            self.revised = at, min(1.05, max(.4, (speed-velocity)/(velocity+incoming)))
        else:
            self.revised = None
            self.skipped = True
            self.motor.revised = False


@dataclass
class Support:
    """Consume every mark in a batch. A blank supersedes a positive point."""
    stamp: float | None = None
    seen: bool | None = None

    def read(self, now, batch):
        for stamp, seen in batch:
            if stamp > now or self.stamp is not None and stamp <= self.stamp:
                raise ValueError("Invalid exposure order")
            self.stamp, self.seen = stamp, seen
        if self.stamp is None or self.seen is None:
            return "unknown point"
        if now-self.stamp >= .070:
            return "stale point"
        return None if self.seen else "missing point"


def envelope(data):
    """Absolute radian limits intersected with the trial's local home window."""
    if "limits" not in data or "home" not in data:
        return None
    home = data["home"]
    if len(home) != 5 or len(data["limits"]) != 5:
        raise ValueError("Expected five joint limits and home angles")
    limits = []
    for x, pair in zip(home, data["limits"], strict=True):
        lo, hi = map(number, pair)
        if not -tau <= lo <= number(x) <= hi <= tau or lo == hi:
            raise ValueError("Invalid home or joint limits in radians")
        limits.append((max(lo, x-radians(8)), min(hi, x+radians(8))))
    return limits[1:4]


def bounded(ref, delta, limits):
    # The absolute grid origin is the acknowledged reference, not zero.
    # Permit round-off only at an exact count boundary.
    if limits is None:
        return None
    result = []
    for x, d, (lo, hi) in zip(ref[1:4], delta, limits, strict=True):
        lower, upper = ceil((lo-x)/COUNT-1e-10), floor((hi-x)/COUNT+1e-10)
        if not lower <= 0 <= upper:
            raise ValueError("Recorded reference outside envelope")
        result.append(max(lower, min(upper, d)))
    return result


def batches(data, exchanges):
    """Bind samples exactly to exchanges. Never round to the next receipt."""
    times = [number(r["sampled"]) for r in exchanges]
    if not times or any(y <= x for x, y in zip(times, times[1:])):
        raise ValueError("Missing or unordered receipts")
    end = times[-1]
    terminal = data.get("terminal_feedback")
    if terminal is not None:
        t = number(terminal["sampled"])
        if (not .016 <= t-end <= .055 or exchanges[-1].get("late")
                or len(terminal["q"]) != 5 or len(terminal["ref"]) != 5
                or not np.allclose(list(map(number, terminal["ref"])),
                                   exchanges[-1]["issued"][:5], rtol=0, atol=1e-8)):
            raise ValueError("Invalid terminal feedback")
        for x in terminal["q"]:
            number(x)
    processing = {}
    for stamp, done, _ in data.get("table_processing", []):
        if number(stamp) in processing or number(done) < stamp:
            raise ValueError("Invalid side processing times")
        processing[stamp] = done
    blade = data.get("survey", {}).get("blade")
    batches = {t: [] for t in times}
    samples = data["samples"]
    last_read = last_stamp = -float("inf")
    tail = orphan = 0
    for s, m, w in zip(samples, data["marks"], data["onset"]["wrist"], strict=True):
        f = frame(s, m, w, blade)
        read, stamp = f[:2]
        if read < last_read or stamp <= last_stamp:
            raise ValueError("Camera batch out of order")
        last_read, last_stamp = read, stamp
        if processing.pop(stamp, stamp) > read:
            raise ValueError("Side mark processed after the consuming read")
        if w is not None:
            start, done = map(number, w)
            if not start <= done <= read:
                raise ValueError("Wrist mark processed outside delivery window")
        if read in batches:
            point = None if "point" not in s else s["point"] is not None
            if point:
                if not isinstance(s["point"], list) or len(s["point"]) != 3:
                    raise ValueError("Expected three coordinates for a reconstructed point")
                for value in s["point"]:
                    number(value)
            batches[read].append((f, point))
        elif read <= end:
            raise ValueError("Camera batch between receipts")
        elif terminal and read == terminal["sampled"]:
            tail += 1
        else:
            orphan += 1
    if processing:
        raise ValueError("Unmatched side processing times")
    return batches, tail, orphan


def acknowledged(data, n):
    """CL1450 receives only the completed movement and its corresponding marks."""
    return dict(data, samples=data["samples"][:n], marks=data["marks"][:n],
                onset=dict(wrist=data["onset"]["wrist"][:n]))


def timing_fault(e, last):
    if "ack" in e or "start" in e or "before_write" in e:
        start, now, before, ack = (number(e[k]) for k in ("start", "sampled", "before_write", "ack"))
        if not start <= now <= before <= ack or last and last.get("ack", start) > start:
            raise ValueError("Invalid acknowledgment clock")
    for k in ("q", "ref", "issued"):
        if len(e[k]) not in (5, 6) or len(e[k]) != len(e["q"]):
            raise ValueError("Expected consistent joint vectors")
        for x in e[k]:
            number(x)
    if len(e["ref"]) == 6 and e["ref"][5] != e["issued"][5]:
        raise ValueError("Gripper reference changed")
    if last and not np.allclose(last["issued"], e["ref"], rtol=0., atol=1e-8):
        raise ValueError("Discontinuous joint reference")
    if e.get("late"):
        return "late acknowledgment"
    if "verified_gap" in e:
        return "verified gap"
    return None


def review(data, profile, *, actor=Pitch):
    """Return the summary and pre-mask comparisons for independent grading."""
    if data.get("version") != 3 or data["summary"].get("demo") is not False:
        raise ValueError("Expected a non-demo Ready v3 drop")
    if data["active"] is None:
        return dict(lesson="inactive", comparisons=[], completed=0), []
    active = number(data["active"])
    log = data["exchanges"]
    batched, tail, orphan = batches(data, log)
    summary = data["summary"]
    if (summary.get("cycles", len(log)) != len(log)
            or summary.get("captures", len(data["samples"])) != len(data["samples"])):
        raise ValueError("Incomplete recording")
    if active not in batched:
        if active <= log[-1]["sampled"]:
            raise ValueError("Activation between receipts")
        return dict(lesson="interrupted", fault="no activation receipt", comparisons=[], completed=0), []
    holds = {number(t) for t in data.get("wrist_relay", {}).get("holds", [])}
    if any(t not in batched or t < active for t in holds):
        raise ValueError("Unmatched optical hold")
    limit = envelope(data)
    session = renew_stream.Session(profile.arm.save(), learn=False)
    body = session.arm.model.w.reshape(3, 8)[:, :3].sum(1).tolist()
    trial = actor(session.model, session.motor, body, .040)
    support = Support()
    completed = excluded = frames = joined = empty = clipped = 0
    previous = cut = reason = fault = None
    comparisons, audit = [], []
    for e in log:
        now = e["sampled"]
        live = now >= active
        issue = timing_fault(e, previous)
        if issue or live and completed and not .020 <= now-previous["sampled"] <= .050:
            fault = issue or "outside profile cadence"
            break
        previous = e
        batch = batched[now]
        frames += len(batch)
        unsupported = support.read(now, [(f[1], point) for f, point in batch])
        p = trial.observe(now, e["q"], e["ref"], [f for f, _ in batch], activated=live)
        actual = trial.receipt(e["issued"])
        if not live:
            continue
        if cut is None and (now in holds or unsupported):
            cut = completed
            reason = "recorded hold" if now in holds else unsupported
        i = completed
        completed += 1
        joined += len(batch) > 1
        empty += not batch
        if not p or p["state"] != "proposal":
            excluded += bool(p)
            continue
        delta = bounded(e["ref"], p["delta"], limit)
        if delta is None:
            continue
        row = dict(i=i, ms=round((now-active)*1000, 5), delta=delta, issued=actual,
                   limited=delta != p["delta"], renewed="renewed" in p)
        audit.append(dict(row, ratio=p["ratio"]))
        if cut is None:
            comparisons.append(row)
            clipped += row["limited"]
    if fault is None:
        if "interval_fault" in summary or summary.get("end") not in ("Optical stream expired", "Time limit"):
            fault = "interrupted or unknown ending"
        elif orphan:
            fault = "unassociated final capture"
        elif completed < 2:
            fault = "incomplete movement"
    result = dict(completed=completed, terminal_frames=tail, unpaired=orphan,
                  frames=frames, joint_batches=joined, empty_reads=empty, excluded=excluded,
                  cut=completed if cut is None else cut, reason=reason,
                  envelope=limit is not None, limited=clipped, fault=fault,
                  comparisons=comparisons, lesson="interrupted" if fault else "frozen")
    return result, audit


class Session:
    """In-memory comparison. Accept only complete movements, never the proposals."""
    def __init__(self, learn=True):
        self.profile = receipt_identity.Session()
        self.last = None
        self.learn = learn

    def replay(self, data):
        result, audit = review(data, self.profile)
        if result["lesson"] == "inactive":
            return result, audit
        if self.last is not None and data["active"] <= self.last:
            raise ValueError("Expected ordered attempts on one host clock")
        if self.learn and not result["fault"]:
            clean = acknowledged(data, result["frames"])
            result["lesson"] = self.profile.replay(clean)["lesson"]
        self.last = max(data["active"], data["exchanges"][-1]["sampled"],
                        (data.get("terminal_feedback") or {}).get("sampled", data["active"]))
        return result, audit


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frozen", action="store_true", help="Keep the starting pitch profile.")
    parser.add_argument("--json", action="store_true", help="Include relative pitch comparisons.")
    args = parser.parse_args()
    session = Session(learn=not args.frozen)
    rows = []
    try:
        paths = sorted(args.folder.glob("*.json"))
        if not paths:
            raise ValueError("Expected a folder of ordered Ready v3 drops")
        for path in paths:
            row, _ = session.replay(json.loads(path.read_bytes()))
            rows.append(row)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError,
            np.linalg.LinAlgError) as exc:
        parser.error(f"Record {len(rows)+1} could not be reviewed ({type(exc).__name__})")
    if args.json:
        print(json.dumps(dict(notice=NOTICE, rows=rows), allow_nan=False))
        return
    print(NOTICE)
    for i, row in enumerate(rows, 1):
        print(i, row["lesson"], "comparisons", len(row["comparisons"]),
              "limited", row.get("limited", 0), "terminal frames", row.get("terminal_frames", 0),
              row.get("reason") or "", row.get("fault") or "",
              "no envelope" if row.get("envelope") is False else "")


if __name__ == "__main__":
    main()

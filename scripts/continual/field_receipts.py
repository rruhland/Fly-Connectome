"""Offline Ready v3 desk reader. Python 3.10+, standard library only.

Consume iter_events() in order. A policy sees Observation, then the logged
Request and Receipt separately. Only the receipt confirms issued radians.
A final feedback sample can close a measured interval without another action.
Attempt.eligible is an end-of-attempt check for committing a shadow profile.
It must never select earlier predictions. There is no command or device API.
"""
from dataclasses import dataclass
import json
from math import isfinite, pi, radians, tau
from pathlib import Path

PIN = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STRIDE = 4.16 / (.8 * 60)  # CL694 normalized action to radians, first five axes
ROUNDING = pi / 4095 + 1e-8  # pinned practice.replay_record tolerance
EPS = 1e-8
NORMAL = ("Optical stream expired", "Time limit")
MAX_BYTES = 32 * 1024 * 1024
Vector = tuple[float, ...]


class InvalidRecord(ValueError):
    """Messages contain no source path, saved profile, pose or raw data."""


def _need(ok, message):
    if not ok:
        raise InvalidRecord(message)


def _num(value):
    _need(type(value) in (float, int) and isfinite(value) and abs(value) < 1e12,
          "Expected a finite numeric reading")
    return float(value)


def _vector(value, n):
    _need(isinstance(value, list) and len(value) == n, "Wrong vector length")
    return tuple(map(_num, value))


def _rows(value):
    _need(isinstance(value, list) and len(value) <= 10000, "Expected a bounded list")
    return value


def _flag(value):
    _need(type(value) is bool, "Expected a boolean status")
    return value


def _same(a, b):
    return len(a) == len(b) and all(abs(x-y) <= EPS for x, y in zip(a, b))


@dataclass(frozen=True, slots=True)
class Frame:
    """One registered side exposure and its optional paired wrist observation.

    Host timestamps are in seconds from first feedback. Marks use pixels.
    Side is 640 × 480, wrist is already rotated to 480 × 640. Face is x,y.
    Ball and wrist are x,y,radius. Point is the logger's optical estimate
    in metres. Missing detections remain None, including on a delivered frame.
    """
    stamp: float
    processed: float | None
    face: Vector | None
    ball: Vector | None
    wrist: Vector | None
    wrist_stamp: float | None
    wrist_processed: float | None
    wrist_repeated: bool
    point: Vector | None


@dataclass(frozen=True, slots=True)
class Observation:
    """Pre-command sample. Joint positions, references and bounds are radians.

    time starts at the first encoder read. since_activation stays None during
    waiting, so no future release countdown is visible. hold and resumed are
    events from the PREVIOUS receipt. The frames tuple may be empty.
    start is the exchange start clock, absent on terminal feedback.
    """
    time: float
    since_activation: float | None
    q: Vector
    ref: Vector
    home: Vector | None
    limits: tuple[Vector, ...] | None
    blade: Vector
    frames: tuple[Frame, ...]
    hold: bool
    resumed: bool
    valid: bool
    start: float | None = None

    @property
    def active(self):
        return self.since_activation is not None


@dataclass(frozen=True, slots=True)
class Request:
    """Logged normalized five-axis proposal. No inference of successful write."""
    normalized: Vector
    sensed: float
    chosen: float
    before_write: float


@dataclass(frozen=True, slots=True)
class Receipt:
    """Actual target after rounding in radians. Retained means no new write."""
    issued: Vector
    ack: float | None
    wrote: bool | None
    retained: bool | None
    hold: bool
    resumed: bool
    valid: bool


@dataclass(frozen=True, slots=True)
class Step:
    observation: Observation
    request: Request | None
    receipt: Receipt | None


@dataclass(frozen=True, slots=True)
class Attempt:
    """Completed offline audit. Keep this metadata outside the policy."""
    steps: tuple[Step, ...]
    complete: bool
    eligible: bool
    reasons: tuple[str, ...]
    partial: bool
    unpaired: int

    def transitions(self):
        """Observed post-activation endpoints, including valid interrupted prefixes."""
        for previous, current in zip(self.steps, self.steps[1:]):
            r = previous.receipt
            if (previous.observation.active and previous.observation.valid and r is not None
                    and r.valid and current.observation.valid):
                yield previous.observation, r, current.observation


def _envelope(data, partial):
    if partial and "home" not in data and "limits" not in data:
        return None, None, None
    home = _vector(data["home"], 5)
    limits = tuple(_vector(pair, 2) for pair in _rows(data["limits"]))
    _need(len(limits) == 5, "Expected five axis limits")
    local = []
    for h, (lo, hi) in zip(home, limits):
        _need(-tau <= lo <= h <= hi <= tau and lo < hi, "Invalid held pose or limits")
        local.append((max(lo, h-radians(8)), min(hi, h+radians(8))))
    return home, limits, tuple(local)


def _inside(values, bounds, tol=EPS):
    return bounds is None or all(lo-tol <= x <= hi+tol for x, (lo, hi) in zip(values, bounds))


def _position(value, n):
    v = _vector(value, n)
    _need(max(map(abs, v)) <= tau, "Unexpected joint units")
    return v


def _mark(value, n, wrist=False):
    if value is None:
        return None
    v = _vector(value, n)
    # Registered side positions can extend outside the raw image rectangle.
    _need(max(map(abs, v[:2])) < 4096 and (n == 2 or 0 < v[2] < 512), "Invalid detector mark")
    if wrist:
        _need(0 <= v[0] < 480 and 0 <= v[1] < 640, "Expected rotated wrist image")
    return v


class _Cameras:
    """Consume by exact feedback time. Later exposures never fill an earlier gap."""
    def __init__(self, data, origin, partial):
        self.samples = _rows(data["samples"])
        self.marks = _rows(data["marks"])
        self.wrist = _rows(data["onset"]["wrist"])
        self.processing = _rows(data.get("table_processing", []))
        self.i = self.j = 0
        self.last = -float("inf")
        self.origin = origin
        self.partial = partial
        self.seen = {}
        self.center = None if partial else _vector(data["center"], 3)

    def take(self, now):
        batch = []
        while self.i < len(self.samples):
            s = self.samples[self.i]
            if not isinstance(s, dict) or s.get("sampled") != now:
                break
            read = _num(s["sampled"])
            t = _num(s["stamp"])
            _need(self.last < t <= read, "Invalid side frame timing")
            self.last = t
            done = None
            if self.j < len(self.processing):
                p, end, native = self.processing[self.j]
                if _num(p) == t:
                    _need(t <= _num(end) <= read, "Side mark unavailable at read")
                    _need(_flag(native) or self.partial, "Expected native processing")
                    done = end-self.origin
                    self.j += 1
            _need(done is not None or self.partial, "Missing side processing time")
            face, ball, wrist = self.marks[self.i]
            face, ball = _mark(face, 2), _mark(ball, 3)
            wrist = _mark(wrist, 3, wrist=True)
            clock = self.wrist[self.i]
            _need((wrist is None) == (clock is None), "Wrist mark and clock disagree")
            wt = wd = None
            repeated = False
            if clock is not None:
                stamp, end = _vector(clock, 2)
                _need(stamp <= end <= read and t-stamp < .065 and stamp <= t+.050,
                      "Wrist mark outside capture window")
                repeated = stamp in self.seen
                earlier, observed = self.seen.setdefault(stamp, (end, wrist))
                _need(wrist == observed and (self.partial or earlier == end),
                      "Conflicting repeated wrist observation")
                wt, wd = stamp-self.origin, end-self.origin
            _need(self.partial or "point" in s, "Missing optical status")
            point = None if s.get("point") is None else _vector(s["point"], 3)
            if self.center is not None and point is not None:
                _need(ball is not None and _same(point[:2], self.center[:2])
                      and -.065 < point[2]-self.center[2] < .5, "Unexpected vertical point geometry")
            batch.append(Frame(t-self.origin, done, face, ball, wrist, wt, wd, repeated, point))
            self.i += 1
        return tuple(batch)

    def finish(self, last):
        # A failed final cycle can leave a processed batch without a feedback
        # record. Never move it onto the preceding action or expose it to policy.
        n = len(self.samples)-self.i
        if n:
            when = _num(self.samples[self.i]["sampled"])
            _need(when > last, "Camera batch has no matching feedback")
            self.take(when)
        _need(self.i == len(self.samples) == len(self.marks) == len(self.wrist)
              and self.j == len(self.processing), "Unaligned camera records")
        return n


def _verified_gap(row, previous):
    gap = row["verified_gap"]
    _need(set(gap) == {"joint", "outcome", "checks", "ref", "output_caps_raw", "start",
                       "sampled", "deadline"}, "Unexpected verified gap fields")
    start, t, end = map(_num, (gap["start"], gap["sampled"], gap["deadline"]))
    _position(gap["ref"], 6)
    _caps(gap["output_caps_raw"])
    return (previous is not None and previous["ack"] <= start < t < end <= start+.050000001
            and .035 <= t-start < .050 and .055 < t-previous["sampled"] <= .075
            and .016 <= row["sampled"]-t <= .040 and t <= row["start"] <= row["sampled"] <= row["start"]+.016
            and previous["issued"] == gap["ref"] == row["ref"]
            and (previous["wrote"] or previous.get("retained"))
            and previous["output_caps_raw"] == gap["output_caps_raw"]
            and gap["joint"] in JOINTS and gap["outcome"] == "verified_outlier"
            and type(gap["checks"]) is int and gap["checks"] == 3
            and not row.get("temperature_verification"))


def _timing(row, prev, active, partial):
    """Validate input continuity before exposing current feedback."""
    now = _num(row["sampled"])
    if not partial or "start" in row:
        start = _num(row["start"])
        _need(start <= now and (prev is None or prev.get("ack", start) <= start),
              "Overlapping exchange clocks")
    gap = "verified_gap" in row
    idle = "idle_gap" in row
    _need(not idle or row["idle_gap"] is True, "Invalid idle gap flag")
    if prev is None:
        _need(not gap and not idle, "Gap without previous read")
        return
    _need(not prev.get("late"), "Read following late exchange")
    dt = now-prev["sampled"]
    regular = .016 <= dt <= .055
    if gap:
        _need(not idle and _verified_gap(row, prev), "Invalid verified gap")
    elif idle:
        _need(not regular and .008 <= dt <= .085 and prev["sampled"] < active
              and prev["wrote"] is False and not prev.get("retained")
              and prev["issued"] == prev["ref"] == row["ref"] and not any(prev["request"]),
              "Invalid idle interval")
    else:
        _need(regular, "Discontinuous feedback clock")


def _request(row, origin, active, ref, limits, partial):
    if partial and "request" not in row:
        return None
    action = _vector(row["request"], 5)
    _need(max(map(abs, action)) <= .8, "Request outside normalized range")
    _need(active or not any(action), "Movement before recorded activation")
    delta = tuple(x+u*STRIDE for x, u in zip(ref, action))
    _need(_inside(delta, limits), "Request outside local limits")
    sensed, chosen, before = map(_num, (row["sensed"], row["chosen"], row["before_write"]))
    _need(row["sampled"] <= sensed <= chosen <= before, "Invalid request clock")
    return Request(action, sensed-origin, chosen-origin, before-origin)


def _caps(raw):
    caps = _vector(raw, 6)
    _need(all(type(x) is int and 0 <= x <= 65535 for x in raw), "Invalid output cap record")
    return caps


def _receipt(row, prev, origin, obs, request, partial, hold, resumed):
    issued = _position(row["issued"], len(row["ref"]))
    _need(_inside(issued, obs.limits, ROUNDING), "Issued target outside local limits")
    _need(len(issued) == 5 or issued[5] == row["ref"][5], "Changed gripper target")
    changed = issued != tuple(row["ref"])
    if request is not None:
        _need(all(abs(x-r-u*STRIDE) <= ROUNDING
                  for x, r, u in zip(issued, obs.ref, request.normalized)),
              "Issued target disagrees with normalized request")
    if not obs.active or hold:
        _need(not changed and (request is None or not any(request.normalized)),
              "Movement during a hold")
    ack = None
    late = _flag(row.get("late", False)) if partial else _flag(row["late"])
    if not partial or "ack" in row:
        ack = _num(row["ack"])
        _need(row["sampled"] <= _num(row["before_write"]) <= ack, "Invalid acknowledgment clock")
        _need(not obs.active or late or ack-row["start"] <= .050000001,
              "Late active acknowledgment without fault")
        ack -= origin
    wrote = None if partial and "wrote" not in row else _flag(row["wrote"])
    retained = _flag(row.get("retained", False)) if wrote is not None or "retained" in row else None
    if wrote is not None or retained is not None:
        _need(not (retained and wrote) and (not changed or wrote), "Unwritten target change")
        _need(bool(wrote or retained) == obs.active, "Wrong active or idle write status")
    if "verified_gap" in row:
        _need(retained and request is not None and not any(request.normalized),
              "Changed target on verified restart")
    _need(partial or obs.active or not (late or "output_caps_raw" in row),
          "Unexpected inactive output metadata")
    if obs.active and (not partial or "output_caps_raw" in row):
        caps = _caps(row["output_caps_raw"])
        if retained:
            _need(prev is not None and (prev.get("wrote") or prev.get("retained"))
                  and row["ref"] == prev["issued"] and caps == tuple(prev["output_caps_raw"]),
                  "Unverified retained target")
    return Receipt(issued[:5], ack, wrote, retained, hold, resumed, obs.valid and not late)


def _stream(data, partial):
    _need(type(partial) is bool and isinstance(data, dict)
          and type(data.get("version")) is int and data.get("version") == 3,
          "Expected a Ready v3 record")
    summary, survey = data["summary"], data["survey"]
    _need(summary["demo"] is False, "Expected a non-demo record")
    if "drive" in data:
        _need(tuple(data["drive"]["joints"]) == JOINTS, "Unexpected joint order")
    native = (summary.get("role") == "pan" and survey.get("profile") == "desk1"
              and data["onset"].get("profile") == "pause2"
              and data.get("wrist_relay", {}).get("profile") == "react1")
    _need(partial or native, "Expected a reactive desk PAN record")
    blade = _vector(survey["blade"], 3)
    _need(0 <= blade[0] < 640 and 0 <= blade[1] < 480 and 45 < blade[2] < 178,
          "Invalid held blade")
    home, bounds, limits = _envelope(data, partial)
    log = _rows(data["exchanges"])
    _need(log, "Missing exchanges")
    origin = _num(log[0]["sampled"])
    active = float("inf") if data["active"] is None else _num(data["active"])
    cameras = _Cameras(data, origin, partial)
    relay = data.get("wrist_relay", {})
    holds = _rows(relay.get("holds", [])) if partial else _rows(relay["holds"])
    resumes = _rows(relay.get("resumed", [])) if partial else _rows(relay["resumed"])
    uses = _rows(relay.get("uses", [])) if partial else _rows(relay["uses"])
    substitutions = _rows(data.get("substitutions", []))
    h = r = sub = u = estimated = 0
    valid = not partial
    prev = prev_receipt = None
    started = False
    terminal = data.get("terminal_feedback")
    for i in range(len(log) + int(terminal is not None)):
        final = i == len(log)
        row = terminal if final else log[i]
        now = _num(row["sampled"])
        if final:
            _need(started and set(row) == {"sampled", "q", "ref"}, "Unexpected terminal feedback")
            _need(not prev.get("late") and .016 <= now-prev["sampled"] <= .055,
                  "Invalid final feedback clock")
        else:
            _timing(row, prev, active, partial)
        n = len(row["q"])
        _need(n in (5, 6) and (n == (5 if final else 6) or partial), "Wrong encoder count")
        q, ref = _position(row["q"], n), _position(row["ref"], n)
        _need(_inside(q, bounds, ROUNDING), "Encoder reading outside saved joint limits")
        _need(_inside(ref, limits, ROUNDING), "Reference outside held limits")
        if prev is None:
            _need(partial or _same(home, ref[:5]), "Initial target differs from held reference")
        else:
            _need(_same(prev["issued"][:n], ref) and (final or len(prev["issued"]) == n),
                  "Discontinuous acknowledged reference")
            _need(prev.get("ack", now) <= now, "Feedback precedes previous acknowledgment")
        batch = cameras.take(now)
        if now == active:
            _need(partial or (batch and i >= 2), "Activation without held reads and camera sample")
            started = True
        _need(started or now < active, "Missing activation read")
        if sub < len(substitutions) and substitutions[sub]["sampled"] == now:
            replacement = substitutions[sub]
            axes = _rows(replacement["axes"])
            _num(replacement["sampled"])
            _need(axes and all(type(k) is int and 0 <= k < 5 for k in axes)
                  and axes == sorted(set(axes)), "Invalid substituted axes")
            _position(replacement["estimates"], len(axes))
            estimated += len(axes)
            valid = False
            sub += 1
        if "verified_gap" in row:
            valid = False
        obs = Observation(now-origin, now-active if started else None, q[:5], ref[:5],
                          home, limits, blade, batch, bool(prev_receipt and prev_receipt.hold),
                          bool(prev_receipt and prev_receipt.resumed), valid,
                          row["start"]-origin if "start" in row else None)
        yield obs
        if final:
            continue
        request = _request(row, origin, started, ref, limits, partial)
        if request is not None:
            yield request
        hold = h < len(holds) and holds[h] == now
        resumed = r < len(resumes) and resumes[r] == now
        _need(not (hold or resumed) or started, "Relay event before activation")
        _need(resumed == (obs.hold and not hold), "Unmatched optical resume")
        if u < len(uses) and uses[u][0] == now:
            _, stamp = _vector(uses[u], 2)
            _need(started and not hold and not resumed and 0 <= now-stamp < .068
                  and stamp in cameras.seen, "Unverified wrist fallback")
            u += 1
        if hold:
            _num(holds[h])
            h += 1
        if resumed:
            _num(resumes[r])
            r += 1
        prev_receipt = _receipt(row, prev, origin, obs, request, partial, hold, resumed)
        yield prev_receipt
        prev = row

    cameras.finish(now)
    _need(h == len(holds) and r == len(resumes) and sub == len(substitutions) and u == len(uses),
          "Unmatched relay or substitution")
    _need(partial or not relay.get("bridges"), "Unexpected extrapolated bridge")
    for key, n in (("estimated_axes", estimated), ("wrist_fallback_reads", u)):
        if key in summary:
            _need(type(summary[key]) is int and summary[key] == n, "Conflicting event count")
    for key, n in (("cycles", len(log)), ("captures", len(cameras.samples))):
        if not partial or key in summary:
            _need(type(summary[key]) is int and summary[key] == n, "Incomplete recording")
    if not partial or "detected_release" in summary:
        _need(summary["detected_release"] is (active != float("inf")), "Conflicting activation status")
    if not partial:
        _need(isinstance(summary.get("end"), str), "Missing ending")


def iter_events(record, *, partial=False):
    """Yield Observation, Request, Receipt in receipt order, then optional feedback.

    Exhaust the iterator for end checks. An invalid suffix can raise InvalidRecord
    after valid observations. Never select a prediction by a later receipt.
    """
    try:
        yield from _stream(record, partial)
    except InvalidRecord:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, OverflowError):
        raise InvalidRecord("Missing or malformed Ready field") from None


def iter_steps(record, *, partial=False):
    """Group events. Send only step.observation to the pre-command policy."""
    obs = req = None
    for event in iter_events(record, partial=partial):
        if isinstance(event, Observation):
            obs = event
        elif isinstance(event, Request):
            req = event
        else:
            yield Step(obs, req, event)
            obs = req = None
    if obs is not None:
        yield Step(obs, None, None)


def parse(record, *, partial=False):
    """Materialize the saved attempt. Only commit compatible memory at the end."""
    steps = tuple(iter_steps(record, partial=partial))
    summary = record["summary"]
    unpaired = len(record["samples"])-sum(len(s.observation.frames) for s in steps)
    reasons = []
    if partial:
        reasons.append("partial evidence")
    if summary.get("end") not in NORMAL or "interval_fault" in summary:
        reasons.append("interrupted or unknown ending")
    if unpaired:
        reasons.append("unpaired final camera batch")
    if any("verified_gap" in r for r in record["exchanges"]):
        reasons.append("verified gap")
    if record.get("substitutions"):
        reasons.append("encoder substitution")
    if any(r.get("late") for r in record["exchanges"]):
        reasons.append("late acknowledgment")
    if record["active"] is not None and not any(s.observation.active for s in steps):
        reasons.append("missing activation receipt")
    complete = not reasons
    if record["active"] is None:
        reasons.append("inactive")
    elif not any(s.observation.active and s.receipt and s.receipt.issued != s.observation.ref
                 for s in steps[:-1]):
        reasons.append("no measured movement interval")
    return Attempt(steps, complete, not reasons, tuple(reasons), partial, unpaired)


def _unique(pairs):
    out = {}
    for key, value in pairs:
        _need(key not in out, "Duplicate JSON key")
        out[key] = value
    return out


def load(path):
    """Read one local JSON file. Do not pass the raw dictionary to a policy."""
    try:
        p = Path(path)
        _need(not p.is_symlink() and p.is_file() and p.stat().st_size <= MAX_BYTES,
              "Expected one local numeric Ready file")
        return json.loads(p.read_bytes(), object_pairs_hook=_unique, parse_constant=_num)
    except InvalidRecord:
        raise
    except (OSError, TypeError, ValueError, RecursionError, OverflowError):
        raise InvalidRecord("Unreadable Ready recording") from None


def read(path, *, partial=False):
    """Read and review one saved file. There are no profile or device writes."""
    return parse(load(path), partial=partial)


def summary(attempt):
    receipts = [s.receipt for s in attempt.steps if s.receipt is not None]
    known = all(r.wrote is not None and r.retained is not None for r in receipts)
    return dict(exchanges=len(receipts),
                waiting=sum(not s.observation.active for s in attempt.steps),
                frames=sum(len(s.observation.frames) for s in attempt.steps),
                written=sum(r.wrote for r in receipts) if known else None,
                retained=sum(r.retained for r in receipts) if known else None,
                terminal=bool(attempt.steps and attempt.steps[-1].receipt is None),
                valid_intervals=sum(1 for _ in attempt.transitions()),
                complete=attempt.complete, eligible=attempt.eligible,
                partial=attempt.partial, unpaired=attempt.unpaired, reasons=attempt.reasons)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Validate saved Ready v3 exchanges offline.")
    parser.add_argument("file", type=Path, nargs="+")
    parser.add_argument("--partial", action="store_true", help="Inspect incomplete examples without learning.")
    args = parser.parse_args()
    rows = []
    for i, p in enumerate(args.file, 1):
        try:
            rows.append(summary(read(p, partial=args.partial)))
        except InvalidRecord as exc:
            parser.error(f"Record {i} failed validation. {exc}")
    print(json.dumps(dict(notice="Offline receipt checks only. No safety or performance assessment.",
                          records=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

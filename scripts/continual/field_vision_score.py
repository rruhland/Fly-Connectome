"""CL1955. Public timestamped optical replay and controlled mark challenges."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import sin, sqrt
from pathlib import Path
from statistics import median
import subprocess

from . import field_receipts as reader
from . import field_vision as vision

ROOT = Path("artifacts/cl1955_field_vision")
PROTOCOL = "9de4c36e9dd2d33749d6def7fd43735e0e07f7b60fdde12bbf6e5847c47abc06"
FOLLOWUP = "a68ac92f7225d8ce9e551c4dff753c88d84a566030bf8339249426b0019a0985"
EARLIER = Path("artifacts/cl1514_setup_lesson")
EXAMPLES = Path("artifacts/cl1952_field_receipts/example")
DELAYS = (.020, .040, .060)
RESPONSES = (67, 133, 200)


def digest(data):
    return sha256(data).hexdigest()


def ms(seconds):
    return None if seconds is None else round(1000*seconds, 2)


def lows(rows):
    """Retrospective face-relative grade only. No feedback into the observer."""
    low, last = [], -float("inf")
    for (ta, a), (tb, b), (tc, c) in zip(rows, rows[1:], rows[2:]):
        if (b is not None and c is not None and 0 < b <= .076 and c > b
                and (a is None or a > b) and tb-last >= .10):
            # A visible rise immediately after a blank has an uncertain low.
            # Reserve its place so the next minimum cannot become the first.
            low.append(tb if a is not None and max(tb-ta, tc-tb) <= .085 else None)
            last = tb
    return low[:2]


def lead(target, cue, age):
    return None if cue is None or target is None else ms(target-age-cue)


def first(seq):
    return next(iter(seq), None)


def report(times, gap, age):
    low = lows(gap)
    approaching, rise, onset = (first(times[key]) for key in ("candidate", "rebound", "engage"))
    return dict(candidate_ms=ms(approaching), engage_ms=ms(onset),
                first_low_stamp_ms=ms(first(low)), second_low_stamp_ms=ms(first(low[1:])),
                candidate_lead_ms=lead(first(low), approaching, age),
                engage_lead_ms=lead(first(low), onset, age),
                rise_ms=ms(rise), rise_to_second_ms=lead(first(low[1:]), rise, age))


def real(pins):
    def public(key):
        path = f"artifacts/real_bouncing/desk65/{key}.csv"
        ref = f"{reader.PIN}:{path}"
        raw = subprocess.check_output(["git", "show", ref])
        pins[ref] = digest(raw)
        return list(csv.DictReader(raw.decode().splitlines()))

    optical, feedback = public("optical"), public("readings")
    result = []
    for n in range(51, 59):
        side = [r for r in optical if int(r["id"]) == n]
        polls = [float(r["read_ms"]) for r in feedback if int(r["id"]) == n]
        by = {}
        for r in side:
            t = float(r["read_ms"])
            assert t < 0 or t in polls
            by.setdefault(t, []).append(r)
        gaps, times, accepted, large = [], dict(candidate=[], rebound=[], engage=[]), 0, 0
        track = vision._Track()
        for now in sorted(set(polls) | by.keys()):
            for r in by.get(now, ()):
                t = float(r["frame_ms"])/1000
                assert t <= now/1000 and (not gaps or t > gaps[-1][0])
                gap = float(r["gap_r"])*vision.RADIUS if r["gap_r"] else None
                gaps.append((t, gap))
                if gap is None or not r["dx_r"] or not r["ball_radius_ratio"]:
                    continue
                ratio = float(r["ball_radius_ratio"])
                mark = vision._Mark(t, float(r["dx_r"])*vision.RADIUS, gap, ratio)
                ok, falling, rise = track.push(mark)
                accepted += int(ok)
                large += int(ok and ratio >= 1.45)
                if falling:
                    times["candidate"].append(now/1000)
                if rise:
                    times["rebound"].append(now/1000)
        row = report(times, gaps, .040)
        # Relative diagnostics only. There is no measured absolute reversal or
        # independent wrist confirmation, so these can never activate Observer.
        row.update(id=n, active_reads=len(polls), waiting_reads=sum(t < 0 for t in by),
                   frames=len(side), accepted=accepted, enlarged_accepted=large,
                   empty=sum(t not in by for t in polls), multiple=sum(len(x)>1 for x in by.values()))
        result.append(row)
    assert sum(r["active_reads"] for r in result) == 205
    assert sum(r["frames"] for r in result) == 225
    return result


class _Earlier(vision.Observer):
    """Diagnostic comparison from the first pass. No extra motion requirement."""
    def _moving(self, b):
        return True


def camera_replay(reads, origin=0.):
    observer, previous = vision.Observer(), _Earlier()
    pilot = None
    times = dict(candidate=[], rebound=[], engage=[])
    gaps, measured = [], 0
    for t, blade, frames in reads:
        out = observer.observe_frames(t, blade, frames)
        if previous.observe_frames(t, blade, frames).engage:
            pilot = t-origin
        for name in times:
            if getattr(out, name):
                times[name].append(t-origin)
        for f in frames:
            y = None
            if f.ball and f.face and blade:
                y = .076*(f.face[1]-f.ball[1])/blade[2]
            gaps.append((f.stamp-origin, y))
        measured += int(out.offset is not None)
    return dict(report(times, gaps, observer.image_age), frames=len(gaps),
                pilot_ms=ms(pilot), pilot_lead_ms=lead(first(lows(gaps)), pilot, observer.image_age),
                measured_reads=measured, turns=len(times["rebound"]))


def archived_reads(row):
    """Use CL1514 detector centers, source stamps and public feedback dates only."""
    by = {}
    for d in row["detections"]:
        by.setdefault(d["gate"]["read"], []).append(d)
    seen, held = set(), []
    blade = None
    for step in row["trace"]:
        now = step["obs"]["now"]
        batch = []
        for d in by.pop(now, ()):
            t = d["gate"]["stamp"]
            face, ball, w = d["face"], d["ball"], d["wrist"]
            if face and blade is None:
                held.append(face)
                if len(held) == 3:
                    blade = tuple(map(median, zip(*held)))
            mark = tuple(w["ball"]) if w and w["ball"] else None
            wt = w["stamp"] if mark else None
            batch.append(reader.Frame(t, now, tuple(face[:2]) if face else None,
                                      tuple(ball) if ball else None, mark, wt,
                                      now if mark else None, wt in seen, None))
            if mark:
                seen.add(wt)
        yield now, blade, tuple(batch)
    assert not by


def development(pins):
    examples = []
    for path in sorted(EXAMPLES.glob("*.json")):
        pins[str(path)] = digest(path.read_bytes())
        data = reader.load(path)
        reads = (e for e in reader.iter_events(data) if isinstance(e, reader.Observation))
        origin = data["active"]-data["exchanges"][0]["sampled"]
        result = camera_replay(((e.time, e.blade, e.frames) for e in reads), origin)
        examples.append(dict(result, example=path.name))
    assert len(examples) == 3
    panels = []
    for path in sorted(EARLIER.glob("active-*.json.gz")):
        raw = path.read_bytes()
        pins[str(path)] = digest(raw)
        for row in json.loads(gzip.decompress(raw)):
            result = camera_replay(archived_reads(row))
            panels.append(dict(result, source=path.name, offer=row["offer"]))
    assert len(panels) == 24
    return examples, panels


POSITIVE = ("clear", "blurred", "blank", "confusing")
NEGATIVE = ("absent", "stationary", "blade_only", "frozen_wrist", "swap",
            "carried_slow", "carried", "carried_fast", "copied_fall")
BLADE = (325., 355., 80.)


def challenge(case, height, period, phase):
    """Synthetic marks on independent clocks. No policy or device execution."""
    if case not in POSITIVE+NEGATIVE:
        raise ValueError("Unknown challenge")
    speed = {"carried_slow":.25, "carried":.60, "carried_fast":1.2}
    t_hit = sqrt(2*(height-vision.CONTACT)/vision.G)

    def down(t):
        t = max(t, 0.)
        if case in ("absent", "stationary", "blade_only"):
            return 0.
        if case in speed:
            return min(.10, t*speed[case])
        if case == "copied_fall":
            t = min(.12, t)
        if t > t_hit:
            t -= t_hit
            return min(height-vision.CONTACT, height-vision.CONTACT-.60*vision.G*t_hit*t+.5*vision.G*t*t)
        return .5*vision.G*t*t

    side = -.30+phase*period
    # Feedback times are distinct from both host stamps.
    for i in range(-9, 20):
        now = i/30
        frames = []
        while side+.005 <= now:
            t, wt = side-.040, side-.012
            side_drop, wrist_drop = down(t), down(wt-.040)
            yface = BLADE[1]
            x = BLADE[0]+.2*sin(201*t)
            y = BLADE[1]-(height-side_drop)*1000+.2*sin(109*t)
            radius = 20.
            if case == "blurred" and 0 < t <= t_hit:
                radius *= 1+.28*vision.G*t
            if case == "blade_only":
                yface -= min(55., 5000.*max(0., t)**2)
            if case == "frozen_wrist":
                wrist_drop = 0.
            if case == "swap" and t > .035:
                x += 72.
            if case == "confusing" and .08 < t < .11:
                x += 33.
            missing = case == "absent" or case == "blank" and .055 < t < .09
            wrist = None if case == "absent" else (250., 192.+820*wrist_drop, 20.)
            frames.append(reader.Frame(side, side+.005, (BLADE[0], yface),
                          None if missing else (x, y, radius), wrist,
                          wt if wrist else None, wt+.003 if wrist else None, False, None))
            side += period
        yield now, BLADE, tuple(frames)


def cases():
    out = []
    for name in POSITIVE+NEGATIVE:
        for height in (.16, .22, .28):
            target = sqrt(2*(height-vision.CONTACT)/vision.G)
            for dt in (.032, .048):
                for phase in (0., .25, .50, .75):
                    r = camera_replay(challenge(name, height, dt, phase))
                    cue = r["engage_ms"]
                    out.append(dict(case=name, height=height, period=dt, phase=phase,
                                    candidate_ms=r["candidate_ms"], pilot_ms=r["pilot_ms"], engage_ms=cue,
                                    lead_ms=round(ms(target)-cue, 2)
                                    if name in POSITIVE and cue is not None else None,
                                    rise_ms=r["rise_ms"]))
    return out


def count(rows, field):
    return sum(r[field] is not None for r in rows)


def budget(rows, field, age=.040):
    vals = [round(r[field]+ms(.040-age), 2) for r in rows if r[field] is not None]
    return dict(n=len(rows), seen=len(vals), median_ms=round(median(vals), 2) if vals else None,
                ahead={str(t):sum(v>=t for v in vals) for t in RESPONSES})


def accuracy():
    """Grade known synthetic pre-crossing motion after forecasts are made."""
    errors, speed, forecast, sigma = [], [], [], []
    for case in ("clear", "blurred"):
        for h in (.16, .22, .28):
            target = sqrt(2*(h-vision.CONTACT)/vision.G)
            for dt in (.032, .048):
                for phase in (0., .25, .50, .75):
                    observer = vision.Observer()
                    for now, blade, frames in challenge(case, h, dt, phase):
                        out = observer.observe_frames(now, blade, frames)
                        if not frames or out.offset is None or out.stamp != frames[-1].stamp:
                            continue
                        at = out.stamp-observer.image_age
                        if not .04 <= at < target or out.velocity is None:
                            continue
                        errors.append(abs(out.offset[1]-(h-.5*vision.G*at**2)))
                        speed.append(abs(out.velocity[1]+vision.G*at))
                        if now < target and out.projected is not None:
                            forecast.append(abs(out.projected[1]-(h-.5*vision.G*now**2)))
                            sigma.append(out.sigma)
    return dict(measurements=len(errors), median_height_error_mm=ms(median(errors)),
                median_speed_error_mm_s=ms(median(speed)), forecasts=len(forecast),
                median_forecast_error_mm=ms(median(forecast)), median_error_scale_mm=ms(median(sigma)),
                above_scale=sum(x>s for x,s in zip(forecast, sigma, strict=True)))


def outputs():
    assert digest((ROOT/"PROTOCOL.md").read_bytes()) == PROTOCOL
    assert digest((ROOT/"FOLLOWUP.md").read_bytes()) == FOLLOWUP
    pins = {str(p):digest(p.read_bytes()) for p in
            (Path(reader.__file__).relative_to(Path.cwd()), Path(vision.__file__).relative_to(Path.cwd()))}
    desk = real(pins)
    examples, panels = development(pins)
    challenge_rows = cases()
    drops = [p for p in panels if p["offer"] != 8]
    held = [p for p in panels if p["offer"] == 8]
    groups = {}
    for name in POSITIVE+NEGATIVE:
        subset = [r for r in challenge_rows if r["case"] == name]
        groups[name] = dict(n=len(subset), early=count(subset, "candidate_ms"),
                            pilot=count(subset, "pilot_ms"), strict=count(subset, "engage_ms"), rises=count(subset, "rise_ms"),
                            lead=budget(subset, "lead_ms") if name in POSITIVE else None)
    scores = dict(desk65_side_only={str(round(age*1000)):dict(
                      early=budget(desk, "candidate_lead_ms", age),
                      rise=budget(desk, "rise_to_second_ms", age)) for age in DELAYS},
                  examples=examples, drops=dict(early=budget(drops, "candidate_lead_ms"),
                                                early_n=count(drops, "candidate_ms"),
                                                pilot=budget(drops, "pilot_lead_ms"),
                                                pilot_n=count(drops, "pilot_ms"),
                                                strict_n=count(drops, "engage_ms"),
                                                strict=budget(drops, "engage_lead_ms"),
                                                rises=count(drops, "rise_ms")),
                  held=dict(n=len(held), early=count(held, "candidate_ms"),
                            pilot=count(held, "pilot_ms"), strict=count(held, "engage_ms")),
                  challenges=groups, synthetic_vertical=accuracy())
    return {"inputs":pins, "scores":scores, "desk65":desk, "panels":panels, "challenges":challenge_rows}


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true", help="Write only missing evidence files")
    args = p.parse_args()
    for key, data in outputs().items():
        path = ROOT/(key+".json")
        raw = (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        assert path.read_bytes() == raw, path
        print(path, digest(raw))


if __name__ == "__main__":
    main()

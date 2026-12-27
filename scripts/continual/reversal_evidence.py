"""CL1647. Predict an upward step during a side-camera interruption.

The observer sees only delivered centers, apparent size, face and clock. Its
unit of memory is an earlier offer, irrespective of how many frames it had.
"""
from dataclasses import dataclass
from itertools import groupby
from math import sqrt
from statistics import median


@dataclass(frozen=True)
class Frame:
    stamp: float
    read: float
    ball: list | None
    face: list | None
    wrist: dict | None


@dataclass(frozen=True)
class Example:
    phase: float
    speed: float | None
    skew: float | None
    rise: bool


def validate(frames):
    seen = {}
    for i, f in enumerate(frames):
        if f.stamp > f.read or (i and (frames[i - 1].stamp >= f.stamp or frames[i - 1].read > f.read)):
            raise ValueError('Side timing')
        if f.wrist:
            stamp, ball = f.wrist['stamp'], f.wrist['ball']
            if stamp > f.read or (stamp in seen and seen[stamp] != ball):
                raise ValueError('Wrist timing or inconsistent reuse')
            seen[stamp] = ball


def wrist_marks(frames):
    """One observation per distinct delivered wrist stamp."""
    return {f.wrist['stamp']: f.wrist['ball'] for f in frames if f.wrist and f.wrist['ball']}


def radius(balls):
    values = [b[2] for b in balls if b]
    if len(values) < 4 or min(values) <= 0:
        raise ValueError('Insufficient calibration')
    return median(values)


def velocity(marks, scale, read, mid):
    if len(marks) < 2:
        return None, None, None
    a, b = sorted(marks)[-2:]
    if read - b > .050 or b - a > .085:
        return None, None, None
    v = .020 * (marks[b][1] - marks[a][1]) / (scale * (b - a))
    return v, 30 * ((a + b) / 2 - mid), (a, b)


def anchors(frames, i, scale):
    """Issue from earlier batches only, newest eligible descent first."""
    now = frames[i]
    for j in range(i - 1, 0, -1):
        a, b = frames[j - 1], frames[j]
        if now.stamp - b.stamp > .160:
            break
        if b.read >= now.read or not (a.ball and b.ball and b.face):
            continue
        dt = b.stamp - a.stamp
        dy = (b.ball[1] - a.ball[1]) / scale
        if dt > .085 or dy < .5:
            continue
        # Advance the interval-average speed by half the observed step.
        speed = .020 * dy / dt + .5 * 9.81 * dt
        gap = .020 * max(0., (b.face[1] - b.ball[1]) / scale - 1.)
        remaining = 2 * gap / (sqrt(speed**2 + 2 * 9.81 * gap) + speed)
        yield j, b.stamp + remaining


def neighbors(bank, phase, speed, skew):
    """One nearest exemplar per earlier offer. Timing alone uses all lessons."""
    timing, paired = [], []
    for n, offer in enumerate(bank):
        if not offer:
            continue
        best = best_pair = None
        for e in offer:
            d = (e.phase - phase)**2
            if best is None or d < best[0]:
                best = (d, n, e.rise)
            if speed is not None and e.speed is not None:
                d += (e.speed - speed)**2 + (e.skew - skew)**2
                if best_pair is None or d < best_pair[0]:
                    best_pair = (d, n, e.rise)
        timing.append(best)
        if best_pair is not None:
            paired.append(best_pair)
    return paired, timing


def vote(choices, default):
    closest = sorted(choices)[:7]
    return sum(x[2] for x in closest) / len(closest) if closest else float(default)


def predict(practice, recent, phase, speed, skew):
    if phase is None:
        return dict.fromkeys(('carry', 'frozen', 'cold', 'phase', 'wrist', 'clock', 'never'), 0.)
    full, side = neighbors(practice + recent, phase, speed, skew)
    n = len(practice)
    baseline = phase > 0

    def combined(eligible):
        return vote([x for x in full if eligible(x[1])] or
                    [x for x in side if eligible(x[1])], baseline)

    return dict(carry=vote(full or side, baseline),
                frozen=combined(lambda i: i < n), cold=combined(lambda i: i >= n),
                phase=vote(side, baseline), wrist=float(speed is not None and speed <= -.15),
                clock=float(baseline), never=0.)


def observe(frames, practice=(), recent=()):
    """Predict the batch, then construct visible lessons for subsequent offers."""
    frames = frames[:36]
    validate(frames)
    # A batch crossing the pause boundary cannot supply its side labels yet.
    side = radius(f.ball for f in frames[:12] if f.read < frames[12].read)
    wrist = radius(wrist_marks(frames[:12]).values())
    marks = wrist_marks(frames[:12])
    lessons, rows = [], []
    for read, indices in groupby(range(12, len(frames)), key=lambda i: frames[i].read):
        batch = list(indices)
        marks.update(wrist_marks(frames[i] for i in batch))
        pending = []
        for i in batch:
            a, b = frames[i - 1:i + 1]
            mid = (a.stamp + b.stamp) / 2
            speed, skew, hand = velocity(marks, wrist, read, mid)
            phases = [(j, 30 * (mid - eta)) for j, eta in anchors(frames, i, side)]
            anchor, phase = phases[0] if phases else (None, None)
            scores = predict(practice, recent, phase, speed, skew)
            rows.append(dict(i=i, read=read, stamp=b.stamp, hand=hand, speed=speed,
                             skew=skew, phase=phase, anchor=anchor, predictions=scores))
            pending.append((a, b, phases, speed, skew))
        if batch[0] == 12:
            side = radius(f.ball for f in frames[:12])
        for a, b, phases, speed, skew in pending:
            if a.ball and b.ball:
                rise = a.ball[1] - b.ball[1] >= .25 * side
                lessons.extend(Example(p, speed, skew, rise) for _, p in phases)
    return dict(side=side, wrist=wrist, rows=rows), tuple(lessons)

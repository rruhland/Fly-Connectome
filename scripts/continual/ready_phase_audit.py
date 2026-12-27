"""Local read-only review of early size interruptions on saved Ready v3 desk records."""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path


NOTICE = ("Offline observations only. Identity, contact and movement permission are unknown. "
          "Times are relative to activation. Stamp age excludes unknown exposure delay.")
EARLY = .150


class Unsupported(ValueError):
    """Only fixed diagnostic messages may leave the reader."""


def need(ok, message):
    if not ok:
        raise Unsupported(message)


def num(value):
    need(type(value) in (float, int) and isfinite(value) and abs(value) < 1.e12,
         "Invalid numeric observation")
    return float(value)


def vector(value, n):
    need(isinstance(value, list) and len(value) == n, "Invalid observation dimensions")
    return tuple(map(num, value))


def center(value, n):
    if value is None:
        return None
    p = vector(value, n)
    need(max(map(abs, p[:2])) < 4096 and (n == 2 or 0 < p[2] < 512), "Invalid image coordinates")
    return p


def ms(t):
    return None if t is None else round(1000*t, 4)


@dataclass(frozen=True)
class Mark:
    stamp: float
    read: float
    processed: bool
    face: tuple | None
    ball: tuple | None
    wrist: tuple | None
    wt: float | None
    repeated: bool
    point: bool
    radius: float | None

    @property
    def ratio(self):
        if self.ball and self.radius:
            return self.ball[2]/self.radius

    @property
    def gap(self):
        if self.ball and self.face and self.radius:
            return (self.face[1]-self.ball[1])/self.radius


def parse(data):
    """Use only samples at/after activation. Remember preactivation wrist reuse."""
    need(isinstance(data, dict) and data.get('version') == 3, "Expected Ready v3 JSON")
    need(data.get('summary', {}).get('demo') is False, "Missing non-demo confirmation")
    need(data.get('active') is not None, "No recorded activation")
    start = num(data['active'])
    survey = data.get('survey', {})
    need(survey.get('profile') == 'desk1', "Need a desk1 survey")
    _, by, width = vector(survey.get('blade'), 3)
    need(45 < width < 178, "Invalid blade survey")
    origin = vector(data.get('center'), 3)
    samples, marks = data.get('samples'), data.get('marks')
    need(isinstance(samples, list) and isinstance(marks, list) and samples
         and len(samples) == len(marks), "Need aligned samples and marks")
    clocks = data.get('onset', {}).get('wrist')
    need(isinstance(clocks, list) and len(clocks) == len(samples), "Need aligned wrist timing")
    processed = {}
    for stamp, done, _ in data.get('table_processing', []):
        t = num(stamp)
        need(t not in processed, "Duplicate side processing entry")
        processed[t] = num(done)
    frames = []
    last_stamp = last_read = previous_wt = None
    witnesses = {}
    scale = None
    scale_count = 0
    for s, mark, clock in zip(samples, marks, clocks, strict=True):
        t, now = num(s['stamp']), num(s['sampled'])
        need(last_stamp is None or (t > last_stamp and now >= last_read), "Unordered side measurements")
        last_stamp, last_read = t, now
        need(t <= processed.get(t, t) <= now, "Side measurement unavailable at read")
        need(isinstance(mark, list) and len(mark) == 3, "Need three aligned detector slots")
        f, b, w = center(mark[0], 2), center(mark[1], 3), center(mark[2], 3)
        need((w is None) == (clock is None), "Wrist timing and presence disagree")
        wt = None
        repeat = False
        if clock is not None:
            wt, done = vector(clock, 2)
            need(wt <= done <= now and t-wt < .065 and wt <= t+.050,
                 "Wrist measurement outside logger timing")
            need(witnesses.setdefault(wt, (done, w)) == (done, w), "Conflicting repeated wrist stamp")
            repeat = previous_wt is not None and wt <= previous_wt
            previous_wt = wt if previous_wt is None else max(previous_wt, wt)
        if now < start:
            continue
        need('point' in s, "Missing position receipts")
        if s['point'] is not None:
            xyz = vector(s['point'], 3)
            need(max(abs(xyz[j]-origin[j]) for j in (0, 1)) < 1.e-6, "Unexpected point geometry")
            # Vertical.observe uses the fixed survey blade center after release.
            # One usable point supplies a provisional scale. Two check it.
            dz = xyz[2]-origin[2]+.026
            if b and abs(dz) > .0001:
                r = (by-b[1])*.020/dz
                need(.20*width-1.e-6 <= r <= .31*width+1.e-6, "Height inconsistent with desk scale")
                need(scale is None or abs(scale-r) <= 1.e-5, "Inconsistent desk scale")
                scale = r if scale is None else scale
                scale_count += 1
        frames.append(Mark(t-start, now-start, t in processed, f, b, w,
                           None if wt is None else wt-start, repeat, s['point'] is not None,
                           scale if scale_count >= 2 else None))
    need(frames and frames[0].read == 0, "Missing activation measurement")
    return frames, width


def receipts(data, frames):
    """Separate completed reads, recent direct points and logged relay events."""
    start = data['active']
    reads = [num(x['sampled'])-start for x in data.get('exchanges', [])]
    need(all(t < u for t, u in zip(reads, reads[1:])), "Unordered control reads")
    need(0. in reads, "No completed activation read")
    reads = [t for t in reads if t >= 0]
    stream = data.get('wrist_relay', {})
    logged = stream.get('profile') == 'react1' and all(
        isinstance(stream.get(k), list) for k in ('holds', 'resumed', 'uses'))
    status = {}
    j = 0
    for t in reads:
        while j < len(frames) and frames[j].read <= t:
            j += 1
        f = frames[j-1]
        status[t] = ('unknown' if not logged else
                     'table' if f.point and t-f.stamp < .070 else 'no recent table point')
    if logged:
        for key, label in [('uses', 'wrist fallback'), ('resumed', 'resumed'), ('holds', 'held')]:
            for obj in stream[key]:
                v = num(obj[0] if key == 'uses' else obj)-start
                need(v in status, "Relay event without completed active read")
                status[v] = label
    for t, u in zip(reads, reads[1:]):
        if not .016 <= u-t <= .055:
            status[u] = 'timing interruption'
    for x in data.get('exchanges', []):
        if 'verified_gap' in x and x['sampled'] >= start:
            status[x['sampled']-start] = 'timing interruption'
    stroke = data.get('stroke8', {})
    phases = None
    if stroke.get('profile') == 'reactive8' and isinstance(stroke.get('phases'), list):
        phases = []
        for t, name in stroke['phases']:
            t = num(t)-start
            need(t in status and name in ('recover', 'rise', 'apex', 'return'), "Invalid phase receipt")
            phases.append([ms(t), name])
    return reads, status, phases


def recent(f):
    return f is not None and 0 <= f.read-f.stamp <= .065


def side(f, width):
    return bool(recent(f) and f.point and f.face and f.ratio and .65 < f.ratio < 1.45
                and .4 < f.gap < 22 and abs(f.ball[0]-f.face[0]) < .76*width)


def velocity(a, b, r):
    """Registered upward speed proxy in m/s, for diagnosis only."""
    if a and b and a.ball and b.ball and r and b.stamp-a.stamp >= .001:
        return .020*(a.ball[1]-b.ball[1])/(r*(b.stamp-a.stamp))


def wrist(a, b):
    """Positive up in the wrist image. Refuse reused or mistimed evidence."""
    if not (a and b and a.wrist and b.wrist):
        return None, 'missing wrist'
    if a.repeated or b.repeated:
        return None, 'repeated wrist'
    for f in (a, b):
        if not 0 <= f.read-f.wt <= .065 or abs(f.stamp-f.wt) >= .035:
            return None, 'wrist timing'
        if not 9 < f.wrist[2] < 55:
            return None, 'wrist size'
    dt = b.wt-a.wt
    u, v = a.wrist, b.wrist
    r = max(u[2], v[2])
    if not (.015 <= dt <= .110 and abs(u[0]-v[0]) < r and .5 < u[2]/v[2] < 2.):
        return None, 'wrist discontinuity'
    return (u[1]-v[1])/(r*dt), None


def side_pair(a, b, width):
    if not (side(a, width) and side(b, width) and .015 <= b.stamp-a.stamp <= .085):
        return False
    dx = b.ball[0]-a.ball[0]
    edge = b.ball[0]-b.face[0]
    return (abs(dx) <= 1.65*b.radius and abs(velocity(a, b, b.radius)) <= 3.5
            and not (abs(edge) > .60*width and edge*dx > 0))


def snapshot(f, status):
    if f is None:
        return None
    return dict(read_ms=ms(f.read), stamp_ms=ms(f.stamp), age_ms=ms(f.read-f.stamp),
                wrist_age_ms=None if f.wt is None else ms(f.read-f.wt),
                wrist_skew_ms=None if f.wt is None else ms(f.wt-f.stamp),
                wrist_reused=f.repeated, point=f.point, processed=f.processed,
                flight=status.get(f.read, 'uncompleted'), gap_r=f.gap, ratio=f.ratio)


def event(frames, i, j, width, reads, status):
    """The large run occupies [i,j). Never search later for a favorable pair."""
    def frame(k):
        return frames[k] if 0 <= k < len(frames) else None

    prev, anchor, final, low, rise = map(frame, (i-2, i-1, j-1, j, j+1))
    r = final.radius
    first = frames[i]
    t = (rise or low or final).read
    begin = bisect_left(reads, first.read)
    end = bisect_right(reads, t)
    path = [status[v] for v in reads[begin:end]]
    if any(f.read not in status for f in frames[i:j+2]):
        path.append('uncompleted')
    prior = bisect_left(reads, low.read)-1 if low is not None else -1
    slope = velocity(anchor, low, r)
    near = velocity(final, low, r)
    hand_before, before_problem = wrist(final, low)
    hand, problem = wrist(low, rise)
    # Evaluate earlier ordinary positions using the scale already known by this run.
    prev, anchor = [replace(f, radius=r) if f else None for f in (prev, anchor)]
    approach = bool(side_pair(prev, anchor, width)
                    and anchor.ball[1]-prev.ball[1] > .26*r and anchor.gap-prev.gap < -.16)
    pair = side_pair(low, rise, width)
    up = bool(pair and (low.ball[1]-rise.ball[1])/r > .40
              and low.gap < 3.8 and rise.gap > 2.2 and rise.gap-low.gap > .35)
    reasons = []
    if not up:
        reasons.append('no ordinary side rise' if low and rise else 'missing following mark')
    if problem or hand <= 10:
        reasons.append(problem or 'no clear wrist rise')
    if not (low and rise and low.processed and rise.processed):
        reasons.append('unverified side processing')
    if not path or set(path) != {'table'}:
        reasons.append('flight continuity unverified')
    if rise and j+2 < len(frames) and frames[j+2].read == rise.read:
        reasons.append('later exposure in same read')
    older = anchor.stamp if anchor else None
    return dict(index=i, count=j-i, large=[snapshot(f, status) for f in frames[i:j]],
                approach=approach, anchor=snapshot(anchor, status),
                low=snapshot(low, status), following=snapshot(rise, status),
                polls=path, span_ms=ms(low.stamp-older) if low and anchor else None,
                prior_age_ms=ms(reads[prior]-older) if prior >= 0 and anchor else None,
                current_age_ms=ms(low.read-older) if low and anchor else None,
                span_up_m_s=slope, adjacent_up_m_s=near, incoming_wrist_r_s=hand_before,
                incoming_wrist_issue=before_problem, wrist_r_s=hand,
                opposed=bool(slope is not None and near is not None and slope*near < 0),
                side_rise=up, supported=not reasons, reasons=reasons)


def review(data):
    frames, width = parse(data)
    reads, status, phases = receipts(data, frames)
    events = []
    i = 0
    while i < len(frames) and frames[i].read < EARLY:
        if (frames[i].ratio or 0.) < 1.45:
            i += 1
            continue
        j = i+1
        while j < len(frames) and (frames[j].ratio or 0.) >= 1.45:
            j += 1
        events.append(event(frames, i, j, width, reads, status))
        i = j
    window = [f for f in frames if f.read < EARLY]
    return dict(example=data.get("synthetic") is True, early=len(window),
                unscaled=sum(f.radius is None for f in window),
                missing=sum(f.ball is None for f in window),
                small=sum(f.ratio is not None and f.ratio <= .65 for f in window),
                side_processing=sum(f.processed for f in window),
                positions=sum(f.point for f in window),
                interruptions=sum(status[t] != 'table' for t in reads if t < EARLY),
                phase_actions=phases, events=events)


def read(path):
    try:
        need(not path.is_symlink() and path.is_file() and path.stat().st_size <= 32*1024*1024,
             "Unsupported file")
        return review(json.loads(path.read_bytes()))
    except Unsupported as exc:
        return dict(skipped=str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, OverflowError):
        return dict(skipped="Unreadable or incomplete record")


def inspect(path):
    try:
        if not path.is_symlink() and path.is_dir():
            files = sorted(p for p in path.glob('*.json') if p.stem.isdecimal())
        else:
            files = [path]
    except OSError:
        files = []
    drops = [read(p) for p in files]
    events = [e for d in drops for e in d.get('events', ())]
    return dict(notice=NOTICE, files=len(files), skipped=sum('skipped' in d for d in drops),
                runs=len(events), supported=sum(e['supported'] for e in events), drops=drops)


def lines(report):
    yield report['notice']
    yield (f"Files reviewed {report['files']-report['skipped']}, skipped {report['skipped']}. "
           f"Early size interruptions {report['runs']}. Possible rises seen by both cameras {report['supported']}.")
    for index, row in enumerate(report['drops'], 1):
        if 'skipped' in row:
            yield f"#{index}  Skipped. {row['skipped']}"
            continue
        if row['example']:
            yield f"#{index}  Synthetic record"
        phase = row['phase_actions']
        phases = ('unavailable' if phase is None else
                  ', '.join(f'{v} at {t:g} ms' for t, v in phase) or 'none')
        yield (f"#{index}  {row['early']} early samples, {row['unscaled']} without scale, "
               f"{row['missing']} missing, {row['small']} small. "
               f"{row['positions']} points, {row['side_processing']} side processing times. "
               f"Logged phase actions {phases}")
        for e in row['events']:
            positions = sum(x['point'] for x in e['large'])
            yield (f"  Oversized detections {e['count']} from {e['large'][0]['read_ms']:g} ms, "
                   f"{positions} with positions. "
                   f"Prior approach {'visible' if e['approach'] else 'uncertain'}. "
                   f"Flight checks {', '.join(e['polls'])}")
            if e['low']:
                conflict = 'opposed signs' if e['opposed'] else 'no observed sign conflict'
                if e['span_up_m_s'] is None or e['adjacent_up_m_s'] is None:
                    conflict = 'slope comparison unavailable'
                yield (f"  First following read {e['low']['read_ms']:g} ms. "
                       f"Side stamp age {e['low']['age_ms']:g} ms. {conflict}")
                low = e['low']
                if low['wrist_age_ms'] is not None:
                    yield (f"  Wrist stamp age {low['wrist_age_ms']:g} ms, "
                           f"wrist minus side stamp {low['wrist_skew_ms']:+g} ms.")
                if e['prior_age_ms'] is not None:
                    yield (f"  Age of pre-gap mark at previous and current polls "
                           f"{e['prior_age_ms']:g} / {e['current_age_ms']:g} ms.")
            yield (f"  Possible rise seen by both cameras at {e['following']['read_ms']:g} ms. Identity unresolved."
                   if e['supported'] else f"  Inconclusive. {', '.join(e['reasons'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help="One saved JSON file or a folder of numbered drops")
    parser.add_argument('--json', action='store_true', help="Include per-observation timing and slopes")
    args = parser.parse_args()
    report = inspect(args.path)
    print(json.dumps(report, allow_nan=False, indent=2) if args.json else '\n'.join(lines(report)))
    if report['files'] == report['skipped']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

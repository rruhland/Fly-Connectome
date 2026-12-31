"""Read the public optics of one copied Ready v3 history. No actuator or clock."""

from dataclasses import dataclass, field
from math import tau
from statistics import median

from . import field_receipts as reader, field_session, field_vision, release_optics, reversal111
from .clear_release97_review import require, relative as ms

NOTICE = ("Offline timing only. A camera cue cannot confirm release, contact or clearance. "
          "The checks can trigger while a person is still holding the ball. "
          "No permission to move. Keep local copies and output private.")


@dataclass
class Cues:
    """The optical calculation knows neither the old trigger nor the action."""
    eyes: object = field(default_factory=field_vision.Observer)
    screen: object = field(default_factory=field_session.Screen)
    motion: object = field(default_factory=reversal111.Detector)
    turn: list | None = None
    paired: list = field(default_factory=list)
    read: int = 0
    rises: int = 0
    descents: int = 0
    wrists: int = 0
    incoming: bool = False
    wrist_motion: bool = False

    def see(self, now, blade, frames):
        self.read += 1
        last = max([self.eyes._wrist, *(f.wrist_stamp for f in frames[:-1] if f.wrist is not None)])
        v = self.eyes.observe_frames(now, blade, frames)
        f = frames[-1] if frames else None
        reason = release_optics._paired(v, self.eyes._rest, list(self.eyes._track.points)[-3:], f, last)
        cue, fresh = self.screen.read(frames, blade, v.stamp, now)
        result = []
        if reason == "paired":
            self.paired.append(self.read)
            result.append(dict(kind="descent", read=self.read, time=now, stamp=f.stamp,
                               wrist=f.wrist_stamp, rest=self.eyes._rest))
        if self.turn is None:
            self.motion.push(frames, blade, now)
            self.wrists += sum(f.wrist is not None and not f.wrist_repeated for f in frames)
            self.incoming |= bool(self.motion.candidates)
            self.wrist_motion |= self.motion.recent is not None
            if fresh:
                self.descents += cue.speed < -.52
                self.rises += cue.speed > .18
                check = self.motion.read(cue)
                if check:
                    self.turn = [now, cue.stamp, cue.height, cue.speed, cue.dt, *check]
                    result.append(dict(kind="reversal", read=self.read, time=now, stamp=cue.stamp,
                                       low=cue.stamp-cue.dt, wrist=self.motion.recent))
        return result

    def reason(self):
        if self.turn:
            return "Reversal found"
        if not self.wrists:
            return "No fresh wrist marks"
        if not self.wrist_motion:
            return "No qualifying wrist displacement"
        if not self.incoming:
            return "No qualifying incoming side track"
        if not self.rises:
            return "No fresh rapid rise"
        return "No matching rapid reversal"


def watches(attempt):
    """A terminal or interrupted feedback sample is never a new opportunity."""
    stream = []
    stopped = None
    for step in attempt.steps:
        o = step.observation
        if o.start is None:
            break
        if not o.valid or o.hold or o.resumed:
            stopped = len(stream)+1
            break
        stream.append(o)
        r = step.receipt
        if r is None or not r.valid or r.hold or r.resumed or r.ack is None or r.ack-o.time > .050+1e-8:
            stopped = len(stream)+1
            break
    return stream, stopped


def scan(stream, pictures=None):
    cues, events = Cues(), []
    for o in stream:
        if pictures is not None:
            pictures.add(o)
        for event in cues.see(o.time, o.blade, o.frames):
            if pictures is not None:
                event["image"] = pictures.check(o, event)
            events.append(event)
    return cues, events


def clocks(attempt):
    """Offsets are from the first valid encoder sample, until display."""
    active = next((s.observation.time for s in attempt.steps if s.observation.active), None)
    changed = next((s for s in attempt.steps if s.receipt and s.receipt.valid
                    and s.receipt.wrote and s.receipt.issued != s.observation.ref), None)
    write = ack = measured = None
    if changed:
        write = changed.request.before_write
        ack = changed.receipt.ack
        q = changed.observation.q
        measured = next((o.time for s in attempt.steps if (o := s.observation).valid
                         and o.time > ack and any(abs(a-b) >= .5*tau/4096
                         for a, b in zip(o.q, q, strict=True))), None)
    return active, write, ack, measured


def describe(attempt, cues, events, stopped, archive=None):
    active, write, ack, enc = clocks(attempt)
    zero = 0. if active is None else active
    side, wrist = {}, {}
    lag, skew, timeline, repeated = [], [], [], 0
    for i, step in enumerate(attempt.steps, 1):
        o = step.observation
        samples = []
        for f in o.frames:
            side[f.stamp] = f.processed
            matched = f.wrist is not None
            if matched:
                wrist[f.wrist_stamp] = (f.wrist_processed, f.wrist)
                repeated += f.wrist_repeated
                skew.append((f.wrist_stamp-f.stamp)*1000.)
            lag.append((o.time-f.processed)*1000.)
            samples.append(dict(side_ms=ms(f.stamp, zero), side_done_ms=ms(f.processed, zero),
               face=f.face is not None, ball=f.ball is not None, wrist_ms=ms(f.wrist_stamp, zero),
               wrist_done_ms=ms(f.wrist_processed, zero), repeated=f.wrist_repeated,
               side_copy=archive.has("table", f.stamp) if archive else None,
               wrist_copy=archive.has("wrist", f.wrist_stamp) if archive and matched else None))
        timeline.append(dict(read=i, time_ms=ms(o.time, zero), examined=i <= cues.read,
                             samples=samples))
    results = []
    for event in events:
        now, stamp, w = (event[k] for k in ("time", "stamp", "wrist"))
        if ack is not None and now > ack:
            status = "after changed write"
        elif active is not None and now > active:
            status = "after logged activation"
        else:
            status = "by logged activation" if active is not None else "during inactive record"
        item = dict(kind=event["kind"], read=event["read"], time_ms=ms(now, zero), status=status,
                    side_ms=ms(stamp, zero), side_done_ms=ms(side[stamp], zero), wrist_ms=ms(w, zero),
                    wrist_done_ms=ms(wrist[w][0], zero), until_ack_ms=ms(ack, now))
        if event["kind"]=="reversal":
            item["low_ms"] = ms(event["low"], zero)
        if "image" in event:
            item["image"] = event["image"]
        results.append(item)
    return dict(notice=NOTICE, origin="first read" if active is None else "logged activation read",
                examined=cues.read, waiting=sum(not s.observation.active for s in attempt.steps),
                first_unusable_read=stopped, unpaired=attempt.unpaired, issues=list(attempt.reasons),
                side_samples=len(side), wrist_unique=len(wrist), wrist_reused=repeated,
                paired_descent=len(cues.paired), reversal=cues.reason(),
                timing_ms=dict(write=ms(write, zero), acknowledgment=ms(ack, zero),
                    first_encoder_difference=ms(enc, zero),
                    median_side_done_to_read=round(median(lag), 4) if lag else None,
                    median_wrist_minus_side=round(median(skew), 4) if skew else None),
                events=results, timeline=timeline)


def review(record, clip=None, *, pixels=False):
    from .ready_optics134_clip import Archive, Pictures
    require(type(record.get("synthetic", False)) is bool)
    parsed = reader.parse(record)
    archive = Archive(record, clip) if clip is not None else None
    require(not pixels or archive is not None)
    stream, stopped = watches(parsed)
    cues, events = scan(stream, Pictures(archive) if pixels else None)
    result = describe(parsed, cues, events, stopped, archive)
    result["synthetic"] = record.get("synthetic", False)
    if archive is not None:
        result["clip"] = archive.summary
    return result

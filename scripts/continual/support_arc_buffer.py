"""CL1982. Offline optical diagnostics on already supplied native Ready rows.

No device, session, data collection or movement interface. Use a fresh reader
for each stationary setup with a known empty pair supplied by the caller.
Rows follow the immutable native edge-grip snapshots in aa3cc1be Views.read.
Use raw unannotated detector coordinates throughout, on one host clock.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .field_receipts import Frame
from .release_optics import Image, Images
from .support_arc import Follow


@dataclass(frozen=True, slots=True)
class Reading:
    side: int
    wrist: int
    paired: bool
    cross: bool
    arc: bool
    follow: bool
    reason: str


def _image(row, side, now):
    stamp, done = row["stamp"], row["processed"]
    if not all(map(isfinite, (stamp, done, now))) or not stamp <= done <= now:
        raise ValueError("Unfinished exposure")
    key, shape = ("edge_color", (480, 640, 3)) if side else ("wrist_color", (640, 480, 3))
    value = row.get(key)
    if not row.get("native") or value is None:
        return None
    if value.dtype != np.uint8 or value.shape != shape:
        raise ValueError("Expected a native image in detector orientation")
    return Image(stamp, done, value)


def _ready(row, side, now):
    empty = _image(row, side, now)
    if empty is None or row["ball"] is not None:
        raise ValueError("Expected an observed empty Ready frame")
    return empty


def _rows(buffer, now, after):
    previous = float("-inf")
    if len(buffer) > 12:
        raise ValueError("Expected a bounded Ready snapshot")
    for row in buffer:
        done, stamp = row["processed"], row["stamp"]
        if not isfinite(stamp) or not isfinite(done) or not previous < stamp <= done:
            raise ValueError("Unordered exposure")
        previous = stamp
        if done > now:
            break
        if stamp > after:
            yield row


def _vector(values, size):
    if values is None:
        return None
    if len(values) != size or not all(map(isfinite, values)):
        raise ValueError("Expected a finite detector mark")
    return tuple(map(float, values))


class Inspector:
    """Return numeric observations, never a control request or authorization.

    Retain only the original empty pair, short tracking history and timestamps.
    The caller supplies immutable snapshots and the measured blade (x, y, r).
    No detector marks are synthesized from absent or unfinished rows.
    """
    def __init__(self, now, table, arm):
        self.empty = _ready(table, True, now), _ready(arm, False, now)
        self.after = max(x.processed for x in self.empty)
        self.watch = Follow()
        self.previous = now
        self.used = set()

    def read(self, now, blade, snapshot):
        if not isfinite(now) or now <= self.previous:
            raise ValueError("Expected a later read")
        sides = list(_rows(snapshot["table"], now, self.after))
        wrists = list(_rows(snapshot["arm"], now, self.empty[1].processed))
        used = self.used.intersection(r["stamp"] for r in wrists)
        side, wrist, frames = [], {}, []
        for row in sides:
            t = row["stamp"]
            image = _image(row, True, now)
            if image is not None:
                side.append(image)
            valid = [r for r in wrists if t-r["stamp"] < .065 and r["stamp"] <= t+.050]
            w = min(valid, key=lambda r: abs(t-r["stamp"]), default=None)
            mark = wt = wd = None
            repeat = False
            if w is not None and w["ball"] is not None:
                wt, wd, mark = w["stamp"], w["processed"], _vector(w["ball"], 3)
                repeat = wt in used
                used.add(wt)
                image = _image(w, False, now)
                if image is not None:
                    wrist[wt] = image
            frames.append(Frame(t, row["processed"], _vector(row["blade"], 2),
                                _vector(row["ball"], 3), mark, wt, wd, repeat, None))
        images = Images(*self.empty, tuple(side), tuple(wrist.values()))
        estimate, flags, _ = self.watch.read(now, _vector(blade, 3), tuple(frames), images)
        if frames:
            self.after = frames[-1].stamp
        self.used, self.previous = used, now
        return Reading(len(side), len(wrist), flags["paired"], flags["cross"],
                       flags["arc"], flags["follow"], estimate.reason)

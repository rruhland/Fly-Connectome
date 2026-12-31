"""Offline timing review of one existing numeric wait1 copy. Python 3.10+."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from . import passive_turn70 as eye, rebound_pair as passive
from .field_receipts import Frame

NOTICE = ("Offline optical timing only. Requires stationary cameras and blade. "
          "A supported ball can produce the same marks. No contact, freedom, "
          "readiness, safety or motion decision.")


def intersection(turn, first, second):
    """Signed discrepancy of incoming and outgoing intersection from 26 mm."""
    g = eye.fv.G
    t, h = first[0]-turn.crossing, first[1]
    s, z = second[0]-turn.crossing, second[1]
    if not 0 < t < s or s-t > .100:
        return
    speed = (z-h)/(s-t)+.5*g*(s+t)
    if speed <= 0:
        return
    height = h+.5*g*t*t-speed*t
    delta = (eye.fv.CONTACT-height)/(speed+turn.incoming)
    return 1000.*(-turn.incoming*delta-.5*g*delta**2)


def timing(packets):
    """Keep the initial report independent of the later chord estimate."""
    observer = eye.Observer()
    result = dict(status="no measured turn")
    initial = None
    for now, blade, frames in packets:
        _, turn = observer.read(now, blade, frames)
        if initial is None and turn is not None:
            initial = turn, observer.side[-1]
            result.update(status="apparent turn", sampled=now, side_stamp=initial[1][0],
                          predicted_stamp=turn.crossing, wrist_rose=turn.wrist_rose)
        elif initial is not None:
            event, point = initial
            if not observer.side or observer.side[-1][0] == point[0]:
                continue
            if point in observer.side:
                d = intersection(event, point, observer.side[-1])
                if d is not None:
                    result.update(checked=now, discrepancy_mm=d)
            break
    return result


def batches(record):
    """Group by actual consuming read. An undated wrist contributes nothing."""
    seen = set()
    for now, group in groupby(record["rows"], key=lambda row:row["sampled"]):
        packet = []
        for row in group:
            face, ball, wrist = row["marks"]
            t, end = row["wrist"] or (None, None)
            repeated = t in seen
            if t is not None:
                seen.add(t)
            # The side processing completion time is absent in wait1.
            # Only the consuming read is guaranteed to have the mark.
            packet.append(Frame(row["stamp"], now, face, ball, wrist if t is not None else None,
                                t, end, repeated, None))
        yield now, record["blade"], tuple(packet)


def assess(record):
    _,_,wrist = passive.optical(record)
    if "interval_fault" in record:
        return dict(status="timing interruption")
    out = timing(batches(record))
    origin = record["rows"][0]["stamp"]
    for k in ("sampled", "side_stamp", "predicted_stamp", "checked"):
        if k in out:
            out[k+"_ms"] = round(1000.*(out.pop(k)-origin), 2)
    return dict(out, distinct_wrist=len(wrist))


def read(path):
    def unique(items):
        obj = dict(items)
        passive.require(len(items) == len(obj))
        return obj
    passive.require(path.is_file())
    with path.open("rb") as stream:
        raw = stream.read(16*1024**2+1)
    passive.require(len(raw) <= 16*1024**2)
    return assess(json.loads(raw, object_pairs_hook=unique))


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("copy", type=Path, help="One existing numeric wait1 copy")
    args = parser.parse_args()
    try:
        report = read(args.copy)
    except (ValueError, OSError, RecursionError, OverflowError):
        parser.error("Could not review the file. Supply one intact numeric wait1 copy.")
    print(json.dumps(dict(notice=NOTICE, **report), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

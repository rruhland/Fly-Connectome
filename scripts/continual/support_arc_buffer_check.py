"""CL1982. Compare synthetic native rows with the ordinary simulated pairing."""
from collections import deque
from time import process_time

import numpy as np

from . import support_arc_buffer as buffer, support_arc_challenge as trial
from .support_arc_radius import presentation


def capture(stream, rows, side):
    """Store only the decoded public detector coordinates and images in memory."""
    read_until = stream.read_until
    key = "edge_color" if side else "wrist_color"

    def read(*args):
        for item in read_until(*args):
            stamp, processed, face, ball = item
            pixels = stream.full.recent[stamp].bgr
            rows.append(dict(stamp=stamp, processed=processed, blade=face[:2] if face else None,
                             ball=ball, native=True, **{key: pixels}))
            yield item
    stream.read_until = read


def empty(image, key):
    return dict(stamp=image.stamp, processed=image.processed, native=True, ball=None,
                **{key: image.bgr})


def compare(i, extra, case):
    p, flags = trial.profile(i, extra)
    world = trial.field.c.Court(p)
    state = world.start
    view = trial.HeldView(i, case, flags)
    table, arm = deque(maxlen=12), deque(maxlen=12)
    capture(view.pair._streams[0], table, True)
    capture(view.pair._streams[1], arm, False)
    direct = trial.observer.Follow()
    records = []
    names = ("paired", "cross", "arc", "follow")
    for k in range(13):
        frames = view.step(state)
        now = float(state[-1, 0])
        images = view.images
        if k==0:
            inspector = buffer.Inspector(-.45, empty(images.empty_side, "edge_color"),
                                         empty(images.empty_wrist, "wrist_color"))
        _, flags, _ = direct.read(now, view.blade, frames, images)
        snapshot = dict(table=list(table), arm=list(arm))
        t0 = process_time()
        sample = inspector.read(now, view.blade, snapshot)
        cost_ms = 1000.*(process_time()-t0)
        matched = {name: getattr(sample, name) for name in names}
        standard = {name: flags[name] for name in names}
        records.append(dict(matched=matched, standard=standard, side=sample.side,
                            wrist=sample.wrist, cpu_ms=cost_ms))
        state = world.step(np.zeros((1, 5)), dense=True)[0]
    return dict(index=i, extra=extra, case=case, records=records)


def check():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    rows = []
    for i in range(trial.N):
        for extra in (0., .04):
            rows.append(compare(i, extra, presentation(i)))
        rows.append(compare(i, 0., ("copy", "shelf", "rear", "line")[i%4]))
        print(i, sum(s["matched"]!=s["standard"] for r in rows for s in r["records"]),
              round(process_time()-t0, 2), flush=True)
    trial.pilot.store("buffer", dict(rows=rows, cpu=process_time()-t0))


if __name__ == "__main__":
    check()

"""CL2085. Pair registered side marks with completed wrist frames, one mode.

The numeric Ready recorder has ALREADY paired its marks. Use this only upstream
of a synthetic recorder with an independent stream of all wrist detections.
Include frames without a detection. Never recover them from old paired marks.
"""
from dataclasses import replace
from math import isfinite


class DeskQueue:
    """One fixed camera mode per instance. Times are host seconds.

    deliver takes a batch of field_receipts.Frame side frames and a sequence
    (stamp, processed, mark_or_None) of *new* wrist frames completed through
    this feedback time. The nearest variant is for historical replay only.
    """
    def __init__(self, *, nearest=False):
        self.nearest = nearest
        self.arm = []
        self.used = set()
        self.t = self.side = self.wrist = -float("inf")

    def deliver(self, now, frames, wrist):
        if not isfinite(now) or now <= self.t:
            raise ValueError("Out of order read")
        self.t = now
        for stamp, done, mark in wrist:
            if not self.wrist < stamp <= done <= now or not isfinite(stamp):
                raise ValueError("Unavailable wrist frame")
            if mark is not None and (len(mark) != 3 or not all(map(isfinite, mark))
                                     or not (0 <= mark[0] < 480 and 0 <= mark[1] < 640 and mark[2] > 0)):
                raise ValueError("Expected a rotated wrist mark")
            self.arm.append((stamp, done, tuple(mark) if mark is not None else None))
            self.wrist = stamp
        if not self.nearest:
            self.arm = self.arm[-12:]  # native ReadyViews arm buffer
        out = []
        for f in frames:
            t = f.stamp
            if f.processed is None or not self.side < t <= f.processed <= now or not isfinite(t):
                raise ValueError("Unavailable side frame")
            self.side = t
            choices = [r for r in self.arm if t-r[0] < .065 and r[0] <= t+.050]
            # An empty detection on the last eligible image masks earlier ones.
            if self.nearest:
                pick = min(choices, key=lambda r: abs(r[0]-t), default=None)
            else:
                pick = choices[-1] if choices else None
            stamp, done, mark = pick if pick and pick[2] is not None else (None, None, None)
            out.append(replace(f, wrist=mark, wrist_stamp=stamp, wrist_processed=done,
                               wrist_repeated=stamp in self.used, point=None))
            if stamp is not None:
                self.used.add(stamp)
        self.arm = [r for r in self.arm if self.side-r[0] < .065]
        self.used.intersection_update(r[0] for r in self.arm)
        return tuple(out)


class Latest:
    """Wrap a fresh synthetic CL1954 Cameras or CL1965 Render instance.

    Expose the same blade and only registered numeric frames. No auxiliary
    images, finger visibility, empty-scene inputs or release labels. Use a
    separate wrapper for each simulated offer, before the first read.
    """
    def __init__(self, camera):
        self.camera = camera
        self.queue = DeskQueue()
        self.check = DeskQueue(nearest=True)
        self.blade = None
        self.differences = []

    def step(self, samples):
        sensor = getattr(self.camera, "pair", self.camera)._streams[1]
        original = sensor.read_until
        if "read_until" in vars(sensor):
            raise ValueError("Expected independent fresh camera stream")
        wrist = []

        def observe(*args):
            for row in original(*args):
                wrist.append((row[0], row[1], row[3]))
                yield row
        sensor.read_until = observe
        try:
            frames = self.camera.step(samples)
        finally:
            del sensor.read_until
        self.blade = self.camera.blade
        now = float(samples[-1, 0])
        if self.check.deliver(now, frames, wrist) != tuple(frames):
            raise ValueError("Original camera rule did not match")
        latest = self.queue.deliver(now, frames, wrist)
        self.differences.append([len(frames), sum(a != b for a, b in zip(frames, latest, strict=True)),
            sum(a.wrist is not None and b.wrist is None for a, b in zip(frames, latest, strict=True)),
            sum(a.wrist is None and b.wrist is not None for a, b in zip(frames, latest, strict=True))])
        return latest

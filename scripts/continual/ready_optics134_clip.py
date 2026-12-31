"""Link saved DropClips frames to *already paired* optical evidence."""

from dataclasses import asdict, dataclass
import json
import math

from . import field_receipts as reader
from . import clear_release97_review as previous

require = previous.require


class Unavailable(ValueError):
    pass


def geometry(data):
    """Bound supported baseline JPEG sizes before requesting any decoding."""
    require(data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9")
    pos = 2
    dims = None
    while pos+4 < len(data):
        require(data[pos] == 255)
        marker = data[pos+1]
        size = int.from_bytes(data[pos+2:pos+4], "big")
        end = pos+2+size
        require(size >= 2 and end < len(data))
        if marker == 0xc0:
            require(dims is None and size == 17 and data[pos+4] == 8 and data[pos+9] == 3)
            dims = (int.from_bytes(data[pos+5:pos+7], "big"), int.from_bytes(data[pos+7:pos+9], "big"))
        elif marker == 0xda:
            require(dims is not None)
            return dims
        else:
            require(marker in (0xe0, 0xc4, 0xdb, 0xdd))
        pos = end
    raise ValueError("Truncated JPEG")


def transforms(record, origin):
    matrices = {}
    rows = reader._rows(record.get("table_transforms", []))
    stamps = {s["stamp"] for s in record["samples"]}
    previous_stamp = -math.inf
    for t, matrix in rows:
        t = reader._num(t)
        require(previous_stamp < t and t in stamps and t-origin not in matrices)
        previous_stamp = t
        if matrix is not None:
            require(isinstance(matrix, list) and len(matrix) in (2, 3))
            matrix = tuple(reader._vector(r, 3) for r in matrix)
        matrices[t-origin] = matrix
    return matrices


def decode(content, camera, matrix):
    import cv2
    import numpy as np
    shape = (480, 640) if camera == "table" else (640, 480)
    require(geometry(content) == shape)
    frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(frame is not None and frame.shape == (*shape, 3))
    if camera == "wrist":
        return frame  # Stored portrait image is already rotated.
    if matrix is None:
        raise Unavailable("Missing table registration")
    m = np.array(matrix)
    full = m if m.shape == (3, 3) else np.vstack([m, [0., 0., 1.]])
    z = full[2] @ np.array([[0., 639., 639., 0.], [0., 0., 479., 479.], [1.]*4])
    if min(z) < 1e-6 or np.linalg.det(full) <= 1e-8 or np.linalg.cond(full) > 1e7:
        raise Unavailable("Unresolved table registration")
    if np.array_equal(full, np.eye(3)):
        return frame
    func = cv2.warpAffine if len(matrix) == 2 else cv2.warpPerspective
    return func(frame, m, (640, 480), flags=cv2.INTER_LINEAR)


class Archive:
    def __init__(self, record, clip):
        require(record.get("active") is not None)
        views = previous.cameras(record, clip)
        self.summary = previous.summarize(views)
        self.clip = clip
        self.zero = record["active"]-record["exchanges"][0]["sampled"]
        self.keys = {}
        meta = json.loads(clip.read("frames.json"))
        origin = record["exchanges"][0]["sampled"]
        for cam in ("table", "wrist"):
            for line in meta[cam]:
                key = cam, line["stamp"]-origin
                require(key not in self.keys)
                self.keys[key] = line["key"]
        # Both already validated timestamps must match *exactly*. Do not
        # reconstruct absolute stamps by adding rounded display offsets.
        for sample in record["samples"]:
            t = sample["stamp"]
            if ("table", t-origin) in self.keys:
                require(any(row["stamp"] == t for row in meta["table"]))
        for pair in record["onset"]["wrist"]:
            if pair and ("wrist", pair[0]-origin) in self.keys:
                require(any(row["stamp"] == pair[0] for row in meta["wrist"]))
        self.registration = transforms(record, origin)
        self.summary.update(registered=sum(m is not None for m in self.registration.values()),
            missing_registration=len(record["samples"])-sum(m is not None for m in self.registration.values()),
            notice="Exact host stamps. Extra clip images are never substituted for missing observations. "
                   "JPEG re-encoding and side registration can change an image check.")

    def has(self, camera, stamp):
        return (camera, stamp) in self.keys

    def get(self, camera, stamp):
        key = self.keys.get((camera, stamp))
        if key is None:
            raise Unavailable("Missing "+camera+" image")
        return decode(self.clip.read(key), camera, self.registration.get(stamp))


@dataclass(frozen=True)
class Copy:
    """A slot even if the copy is missing. Preserve original reference selection."""
    source: object
    camera: str
    stamp: float
    processed: float

    @property
    def bgr(self):
        return self.source.get(self.camera, self.stamp)


class Pictures:
    """Evaluate only the slots used by each check, after the consuming read."""
    def __init__(self, source):
        from . import isolation119
        self.source = source
        self.history = [isolation119.History(False), isolation119.History(True)]

    def add(self, obs):
        side, wrist = self.history
        for f in obs.frames:
            side.samples.append((Copy(self.source, "table", f.stamp, f.processed), f.ball))
            if f.wrist is not None and not f.wrist_repeated:
                wrist.samples.append((Copy(self.source, "wrist", f.wrist_stamp, f.wrist_processed), f.wrist))
        for view in self.history:
            while view.samples and obs.time-view.samples[0][0].stamp > .60:
                view.samples.popleft()

    def raw(self, obs, event):
        from . import field_proof129 as initial, field_proof129_dual as later
        from . import isolation119_contrast as contrast
        parts = {}
        if event["kind"] == "descent":
            rest = event["rest"]
            parts["flanks"] = []
            refs = ((rest.x, rest.y, rest.radius), rest.wrist)
            for k, view, ref, key in zip(("side", "wrist"), self.history, refs, ("stamp", "wrist")):
                part = initial.compare(view, event[key], ref)
                parts[k] = asdict(part) if part else None
                parts["flanks"].append(later.retreat(view, ref, parts[k]))
            return parts, later.early(parts)
        for k, view in zip(("side", "wrist"), self.history):
            part = view.low(event["low"], obs.blade, contrast.measure)
            parts[k] = asdict(part) if part else None
        return parts, later.late(parts)

    def check(self, obs, event):
        try:
            parts, ok = self.raw(obs, event)
        except Unavailable as exc:
            return dict(result="unavailable", reason=str(exc))
        if parts["side"] is None or parts["wrist"] is None:
            return dict(result="unavailable", reason="Missing mark, valid crop or earlier reference")
        if event["kind"] == "descent" and any(v is None for v in parts["flanks"]) and not ok:
            return dict(result="unavailable", reason="Insufficient visible flanks")
        keys = {}
        for label in ("side", "wrist"):
            part = parts[label]
            before = part.get("before", part.get("reference"))
            keys[label] = dict(reference_ms=previous.relative(before, self.source.zero),
                               sample_ms=previous.relative(part["stamp"], self.source.zero))
        return dict(result="seen" if ok else "withheld", slots=keys)

"""CL1713. Generate identical camera histories through the first differing exposure."""
import argparse
import gzip
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from . import chroma_speed, desk_cameras as cam, desk_marks, exposure_shape, row_exposure

ROOT = Path("artifacts/cl1713_exposure_shape")
FILE = ROOT / "views.json.gz"
LAWS = (0., .49, .72)
TICK = 1 / 30


def inputs():
    files = [Path(m.__file__) for m in (cam, desk_marks, exposure_shape, row_exposure, chroma_speed)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files + [Path(__file__), ROOT / "PROTOCOL.md"]}


def scene(room, offer, shift):
    rng = np.random.default_rng(1713000 + room)
    u = rng.uniform
    d, y, z = u(.505, .59), u(-.03, .03), u(.154, .184)
    rig = cam.Rig(table_at=(d, y, z), table_aim=(-1., -y/d, u(-.095, -.06)),
                  table_f=u(520, 580), wrist_f=u(233, 255),
                  wrist_aim=(u(-.04, .04), 1., u(.42, .52)))
    sensors = [cam.Sensor(shutter=u(.021, .031), age=u(.041, .056) - shift,
                          quality=int(u(73, 95)), gain=u(.82, 1.), samples=7) for _ in range(2)]
    scan = (0., .032, -.032)[room % 3]
    seed = 17130000 + room * 20 + offer * 2
    rng = np.random.default_rng(seed)
    u = rng.uniform
    release, h = u(.17, .193), u(.167, .23)
    fall = sqrt(2 * h / 9.81)
    contact = release + fall
    origin = np.array([u(-.009, .009), u(-.008, .008), .026])
    drift = np.array([u(-.023, .023), u(-.04, .04), 0.])
    empty = cam.Frame(None, np.zeros(3), np.eye(3))

    def sample(t, law):
        f = max(0., t - release)
        if f < fall:
            height = h - 4.905 * f*f
        else:
            height = 4.905 * (f - fall) * max(0., fall + 2 * law * fall - f)
        ball = origin + f * drift + height * cam.UP
        return cam.Frame(ball, empty.base, empty.rotation, ball if not f else None)

    films = [dict(room=room, offer=offer, scan=scan, coefficient=law,
                  contact=contact, deadline=contact + 2*law*fall if law else None,
                  side=[], wrist=[]) for law in LAWS]
    for index, name in enumerate(("side", "wrist")):
        sensor = sensors[index]
        stream = row_exposure.RowStream(rig, sensor, bool(index), seed + index, scan)
        tracks = [desk_marks.LightTrack() if index else desk_marks.PersistentStreak() for _ in LAWS]
        angle = u(.01, .036)
        background = stream.image(-.05, lambda t: empty)
        references = []
        ready = None
        shared = 0
        # Sample each view on its own clock. A stamp precedes availability by 4.81 ms.
        for k in range(18):
            stamp = angle + k*.03328 + u(-.0013, .0013)
            read = ceil((stamp + .00481) / TICK) * TICK
            stream.index = k + 1
            # Use the last nonzero quadrature node, including fractional rows.
            same = stamp - sensor.age + stream.bins[-1][0] <= contact
            shared += int(same)
            image = None
            for j, (law, track, film) in enumerate(zip(LAWS, tracks, films, strict=True)):
                if image is None or not same:
                    image = stream.image(stamp, lambda t: sample(t, law))
                ball = track.locate(stamp, image)
                if not index and ball is None:
                    ball = desk_marks.small_recovery(track, stamp, image)
                if k < 3:
                    if j == 0:
                        references.append((image, ball))
                    continue
                if ready is None:
                    ready = exposure_shape.Ready(background, references)
                t0 = process_time()
                obs = ready.observe(image, ball)
                if obs is not None:
                    costs.append(process_time() - t0)
                if obs is not None and not index:
                    center, _ = desk_marks.black_face(image)
                    obs["gap"] = (center[1] - ball[1]) / ready.radius if center is not None else None
                film[name].append(dict(stamp=stamp, read=read, mark=obs))
        assert shared >= 3
        for film in films:
            assert film[name][:shared-3] == films[0][name][:shared-3]
            film[name + "_shared"] = shared - 3
    return films


def run(shift=0.):
    start = process_time()
    cv2.setNumThreads(1)
    records = []
    for room in range(0 if shift == 0. else 10, 18):
        for offer in range(2):
            records.extend(scene(room, offer, shift))
        print("room", room, "cpu", round(process_time() - start, 2), flush=True)
    print("Observed crops", len(costs), "ms median / p99", np.percentile(costs, [50, 99])*1000)
    return dict(pins=inputs(), views=records, numpy=np.__version__, opencv=cv2.__version__)


costs = []
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    blob = json.dumps(run(), allow_nan=False, separators=(",", ":")).encode()
    if args.record:
        with FILE.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(FILE.read_bytes()) != blob:
        raise ValueError("Reproduction disagrees with recorded views")

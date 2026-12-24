"""CL853. Exact bounded reuse of offline CL845/851 camera exposures."""
from contextlib import contextmanager
from dataclasses import dataclass
from pickle import dumps
from unittest.mock import patch

from . import desk_cameras as optics


@dataclass
class Stats:
    hits: int = 0
    rendered: int = 0
    stored: int = 0
    payload_bytes: int = 0


def _pixels(a):
    return a.dtype.str, a.shape, a.tobytes()


def _scene(stream, stamp, times, frames):
    rig = stream.rig
    # The CL798 mount changes the wrist transform via a context-dependent
    # method. Include the actual projections' inputs, even on equal poses.
    lens = tuple(rig.wrist(f) for f in frames) if stream.wrist else rig.table()
    faces = tuple(rig.face(f) for f in frames)
    # Compare full immutable bytes. Never deserialize a pickle or rely on
    # hashes alone. Local rig subclasses need not be pickleable.
    return dumps((vars(rig), vars(stream.sensor), stream.wrist, stream.index, stamp,
                  times, frames, lens, faces), protocol=5)


@contextmanager
def shared(*, max_bytes=96 << 20, max_images=160):
    """Enter inside study.view(g), once per seed, in a single-threaded worker.

    The first exposures remain resident, preserving common prefixes even
    when a later trajectory is very long. Capacity counts image and key
    payloads. The entry limit also bounds Python bookkeeping.
    """
    if max_bytes < 0 or max_images < 0:
        raise ValueError("Negative exposure budget")
    stats = Stats()
    entries, backgrounds = {}, {}
    stream_type = optics.Stream
    positions = set()
    full = max_bytes == 0 or max_images == 0

    def image(stream, stamp, sample):
        nonlocal full
        position = stream.wrist, stream.index
        if full and position not in positions:
            stats.rendered += 1
            return original(stream, stamp, sample)
        times = tuple(map(float, stream.sensor.exposure(stamp)))
        frames = tuple(sample(t) for t in times)
        key = _scene(stream, stamp, times, frames)
        # Intern exact byte snapshots across exposures, checking even in-place
        # changes to the background or sensor noise on a later call.
        pixels = (_pixels(stream.background), _pixels(stream.noise))
        token = backgrounds.get(pixels)
        if token is not None:
            hit = entries.get((token, key))
            if hit is not None:
                stats.hits += 1
                return hit.copy()  # downstream overlays may write to their image

        # The original renderer receives the samples already taken in order.
        it = iter(zip(times, frames, strict=True))
        def captured(t):
            when, frame = next(it)
            if t != when:
                raise RuntimeError("Exposure clock changed during rendering")
            return frame

        result = original(stream, stamp, captured)
        if next(it, None) is not None:
            raise RuntimeError("Incomplete exposure")
        stats.rendered += 1
        cost = result.nbytes + len(key)
        if token is None:
            cost += sum(len(p[2]) for p in pixels)
        if not full and stats.payload_bytes + cost <= max_bytes:
            if token is None:
                token = len(backgrounds)
                backgrounds[pixels] = token
            entries[token, key] = result.copy()
            stats.stored += 1
            stats.payload_bytes += cost
            positions.add(position)
            full = len(entries) >= max_images
        else:
            full = True
        return result

    original = stream_type.image
    try:
        with patch.object(stream_type, "image", image):
            yield stats
    finally:
        entries.clear()
        backgrounds.clear()

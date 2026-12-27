"""CL1795. Passive camera-response challenges on fixed simulated motion."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import side_mass

ROOT = Path('artifacts/cl1795_side_realism')
PLAN = ROOT / 'PROTOCOL.md'
LOCK = 'ef66a5e39c46cb1d89a4b72f1434e5afd83267c7adf128a765ddee16492437f4'
LOSSES = (4, 5, 6, 7, 22, 23)
CASES = (*LOSSES, 9, 17, 0, 12, 24, 25, 26, 27)
CALIBRATION = (1, 2, 3, 8, 10, 11, 13, 14, 15, 16, 18, 19)
SCENES = ('original', 'gamma', 'shaded')
ROLES = ('local', 'fixed')
LINEAR = (np.arange(256, dtype=np.float32) / 255.) ** 2.2


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}


def encode(mean):
    return np.power(np.clip(mean, 0., 1.), 1/2.2) * 255.


def light(x, y):
    """Diffuse illumination on the visible hemisphere, in linear radiance."""
    z = np.sqrt(np.maximum(0., 1.-x*x-y*y))
    cosine = (z-.4*x-.6*y) / np.sqrt(1.52)
    return .45 + .55*np.clip(cosine, 0., 1.)


def shade_delta(delta, radiance, rim):
    """Apply shading only within the projected sphere, before integration."""
    import cv2
    if rim is None:
        return
    lo, hi = rim.min(axis=0), rim.max(axis=0)
    cx, cy = (lo+hi)*.5
    rx, ry = (hi-lo)*.5
    left, top = np.maximum(0, np.floor(lo).astype(int)-2)
    right, bottom = np.minimum(delta.shape[1::-1], np.ceil(hi).astype(int)+3)
    if right <= left or bottom <= top:
        return
    yy, xx = np.ogrid[top:bottom, left:right]
    factor = light((xx-cx)/rx, (yy-cy)/ry)
    mask = np.zeros(factor.shape, np.uint8)
    cv2.fillConvexPoly(mask, (np.rint(rim)-[left, top]).astype(np.int32), 255, cv2.LINE_AA)
    box = np.s_[top:bottom, left:right]
    delta[box] += radiance[box]*((factor-1.)*mask/255.)[:, :, None]


def expose(stream, frames, angle):
    """Keep the existing sensor noise, JPEG pipeline and measured rotation."""
    import cv2
    from . import desk_cameras as optics
    assert not stream.wrist and len(frames) == stream.sensor.samples
    sensor = stream.sensor
    lens = stream.rig.table()
    total = np.zeros(stream.background.shape, np.float32)
    radiance, delta = np.zeros_like(total), np.zeros_like(total)
    for frame in frames:
        image = stream.background.copy()
        optics.paint(image, lens, stream.rig, frame)
        cv2.accumulate(image, total)
        sample = cv2.LUT(image, LINEAR)
        radiance += sample
        if frame.ball is not None:
            shade_delta(delta, sample, lens.sphere(frame.ball))

    def finish(values):
        raw = cv2.convertScaleAbs(values)
        noise = np.roll(stream.noise, 23*stream.index, axis=0)
        raw = cv2.add(raw, cv2.merge([noise]*3), dtype=cv2.CV_8U)
        raw = cv2.GaussianBlur(raw, (5, 5), 1.15)
        ok, packet = cv2.imencode('.jpg', raw, [cv2.IMWRITE_JPEG_QUALITY, sensor.quality])
        assert ok
        out = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        if angle:
            h, w = out.shape[:2]
            matrix = cv2.getRotationMatrix2D(((w-1)*.5, (h-1)*.5), angle, 1.)
            out = cv2.warpAffine(out, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return out

    return dict(original=finish(total*(sensor.gain/sensor.samples)),
                gamma=finish(encode(radiance/sensor.samples)*sensor.gain),
                shaded=finish(encode((radiance+delta)/sensor.samples)*sensor.gain))


class History:
    """One genuine camera history. Single-frame alternatives cannot update it."""
    def __init__(self, fixed):
        from .desk_marks import PersistentStreak
        self.track = PersistentStreak()
        self.fixed = np.asarray(fixed, np.float32)
        self.readers = {role: side_mass.Reader() for role in ROLES}

    def read(self, stamp, image, *, genuine, removed):
        from .desk_marks import small_recovery
        tracker = self.track if genuine else deepcopy(self.track)
        raw = tracker.locate(stamp, image)
        if raw is None:
            raw = small_recovery(tracker, stamp, image)
        out = dict(raw=raw, hash=sha256(image.tobytes()).hexdigest())
        for role, reader in self.readers.items():
            # Reader.read returns a proposal before updating. On an alternative
            # a missing label disables all learning, even if its tracker sees it.
            data = reader.read(stamp, image, raw if genuine and not removed else None)
            if role == 'fixed' and reader.setup is not None:
                reader.setup = (self.fixed, *reader.setup[1:])
            out[role] = data
        return out


def accepts(data):
    return bool(data and side_mass.consistent(data['mark'], data['radius'], data['area']))

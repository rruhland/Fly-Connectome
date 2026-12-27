"""CL1810. Add gripper motion to CL1805's independent camera family."""
from pathlib import Path
import sys

import numpy as np

from . import gripper_line_images as source
from . import wrist_stabilize_images as measured
from .wrist_stabilize_images import ROOT, replay

ANGLES = (0, -6, 6)


def in_camera_frame(xyz, times, degrees):
    """Equivalent to rotating the rigid camera about world (0,-.30,0)."""
    anchor = np.array([0., -.30, 0.])
    phase = np.clip((times-.110)/.100, 0., 1.)
    theta = np.deg2rad(degrees)*.5*(1.-np.cos(np.pi*phase))
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = (xyz-anchor).T
    return np.column_stack([x*c+y*s, y*c-x*s, z])+anchor


class Turning(source.Wrist):
    degrees = 0

    def centers(self, times, kind):
        xyz = super().centers(times, kind)
        return in_camera_frame(xyz, times, self.degrees) if self.degrees else xyz


def acquire(seq):
    import cv2

    start = replay.cpu()
    protocol = ROOT/'PROTOCOL.md'
    assert replay.digest(protocol) == measured.LOCK
    wrist = source.ROOT/f'images-{seq}.json.gz'
    side = source.scene.ROOT/f'panel-{seq}.json.gz'
    previous, panel = map(replay.load, (wrist, side))
    for prior in (previous, panel):
        assert replay.pin(map(Path, prior['pins'])) == prior['pins']
    files = [Path(__file__), Path(measured.__file__), Path(measured.pixels.__file__),
             Path(source.__file__), Path(source.scene.__file__), protocol, wrist, side]
    rows = []
    for ref, scene in zip(previous['rows'], panel['rows'], strict=True):
        s = source.scene.install(seq, scene['g'])
        f = source.scene.release(seq, scene['g'], scene['k'])
        assert f.seed == ref['seed']
        cam = Turning(s, f)
        series = []
        for j, (prior, t) in enumerate(zip(ref['series'], scene['stamps'], strict=True)):
            noise = cam.noise(1000+j)
            stamp = t-cam.delta
            times, _ = cam.timing(stamp)
            variants = {}
            for degrees in ANGLES:
                if degrees and max(times) <= .110:
                    continue
                cam.degrees = degrees
                items = {}
                for k, old in prior.items():
                    assert old['stamp'] == stamp
                    raw, _ = cam.image(j, stamp, k, noise)
                    image = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    expected = dict(old, digest=old['hash']) if not degrees else None
                    items[k] = measured.observed(image, expected)
                variants[str(degrees)] = items
            series.append(dict(stamp=stamp, variants=variants))
        rows.append(dict(seed=f.seed, series=series))
    data = dict(seq=seq, rows=rows, pins=replay.pin(files), cpu=replay.cpu()-start)
    replay.archive(ROOT/f'transfer-{seq}.json.gz', data)
    print('CL1805', seq, round(data['cpu'], 2), flush=True)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for seq in range(*map(int, sys.argv[1:])):
        if not (ROOT/f'transfer-{seq}.json.gz').exists():
            acquire(seq)

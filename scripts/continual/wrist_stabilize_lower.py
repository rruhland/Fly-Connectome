"""CL1810. Wrist-only held motion controls, outside original hardware and action paths."""
from pathlib import Path
import sys

import numpy as np

from . import wrist_stabilize_transfer as transfer
from .wrist_stabilize_images import ROOT, replay, observed

LOCK = '8e68161d8433c814faadd641b008868f814ab3fd777ef7916de0d10dfc90db25'
KINDS = ('steady', 'accelerating')


class Supported(transfer.Turning):
    kind = None

    def centers(self, times, kind):
        assert self.fall.held and kind == 'genuine' and self.kind in KINDS
        t = np.maximum(times, 0.)
        delta = .65*t if self.kind=='steady' else 3.*t*t
        xyz = np.tile(self.fall.pos, (len(t), 1))
        xyz[:, 2] -= delta
        return transfer.in_camera_frame(xyz, times, self.degrees) if self.degrees else xyz


def acquire(i):
    import cv2

    start = replay.cpu()
    protocol = ROOT/'FALL.md'
    assert replay.digest(protocol) == LOCK
    previous = ROOT/f'transfer-{i}.json.gz'
    source = transfer.source.scene.ROOT/f'panel-{i}.json.gz'
    files = [protocol, Path(__file__), Path(transfer.__file__), Path(transfer.measured.__file__),
             previous, source, Path(transfer.measured.pixels.__file__)]
    rows = []
    for ordinary, panel in zip(replay.load(previous)['rows'], replay.load(source)['rows'], strict=True):
        if not panel['fall']['held']:
            continue
        setup = transfer.source.scene.install(i, panel['g'])
        held = transfer.source.scene.release(i, panel['g'], panel['k'])
        assert held.held and held.seed == ordinary['seed']
        cam = Supported(setup, held)
        for kind in KINDS:
            cam.kind = kind
            series = []
            for j, ref in enumerate(ordinary['series']):
                t = ref['stamp']
                times, _ = cam.timing(t)
                if max(times) <= 0.:
                    series.append(ref)
                    continue
                z = cam.noise(1000+j)
                variants = {}
                for angle in transfer.ANGLES:
                    if angle and max(times)<=.110:
                        continue
                    cam.degrees = angle
                    raw, _ = cam.image(j, t, 'genuine', z)
                    im = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    variants[str(angle)] = dict(genuine=observed(im))
                series.append(dict(stamp=t, variants=variants))
            rows.append(dict(kind=kind, seed=held.seed, series=series))
    assert len(rows)==6
    data = dict(rows=rows, pins=replay.pin(files), cpu=replay.cpu()-start)
    replay.archive(ROOT/f'lower-{i}.json.gz', data)
    print(i, round(data['cpu'], 2), flush=True)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for i in range(*map(int, sys.argv[1:])):
        if not (ROOT/f'lower-{i}.json.gz').exists():
            acquire(i)

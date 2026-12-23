"""CL715. Side image, quantized arm FK and fixed background observation screen."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
import numpy as np
from . import desk_cameras as optics
from .desk_camera_score import fixture
from .flexible_desk import World

ROOT = Path('artifacts/cl715_visible_settling')
CASES = ('rigid', 'shake', 'flex', 'both')


class Observer:
    """Measure apparent rise in mm relative to background and moving arm."""
    def __init__(self):
        self.gray = None
        self.corners = None

    def measure(self, image, rigid_mm):
        import cv2
        from .desk_marks import black_face
        center, shape = black_face(image)
        if center is None:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.gray is None:
            self.gray = gray
            self.y = float(center[1])
            self.height = rigid_mm
            radius = np.sqrt(np.linalg.eigvalsh(shape)[-1])
            self.scale = float(76/radius)
            mask = np.full_like(gray, 255)
            # Exclude the blade and shaft, keep distant background corners.
            mask[max(0, int(self.y-radius)):int(self.y+radius), :] = 0
            self.corners = cv2.goodFeaturesToTrack(gray, 80, .05, 10, mask=mask)
        if self.corners is None:
            return None
        moved, ok, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.corners, None,
                                                  winSize=(15, 15), maxLevel=1)
        valid = ((ok != 0) & (error < 10)).ravel()
        shifts = (moved-self.corners)[valid, 0, 1]
        if len(shifts) < 4:
            return None
        bg = float(np.median(shifts))
        raw = float((self.y-center[1])*self.scale - (rigid_mm-self.height))
        return dict(raw=raw, corrected=raw+bg*self.scale, background_px=bg,
                    corners=len(shifts), scale=self.scale)


def shake(image, dv):
    import cv2
    return cv2.warpAffine(image, np.array([[1., 0., 0.], [0., 1., dv]]),
                          (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def aligned(reads, stamp, delay=.040):
    times, heights = zip(*reads, strict=True)
    if stamp-delay > times[-1]:
        raise ValueError('Missing encoder read')
    return float(np.interp(stamp-delay, times, heights))


def generate(index, tape, mode):
    # Ground truth stays on this side of the observer.
    rig, sensor = fixture(mode)
    cam = rig.table()
    world = World(rig, 71500+index, 'still')
    if mode == 'moved':
        world.flex.omega *= 1.27
    streams = [optics.Stream(rig, sensor, False, 71500+index) for _ in range(2)]
    observers = {k: Observer() for k in CASES}
    rows, reads, prior = [], [], [0.]*5
    last_change = None
    for sample in tape:
        i = sample['t']
        stamp = i/30.
        h = sample['height']
        reads.append((stamp, h))
        if sample['u'] != prior:
            last_change = i
            prior = sample['u']
        if i >= -10:
            def scene(t, flexible):
                f = world.sample(t)
                return replace(f, ball=None, fingers=None, flex=f.flex if flexible else 0.)
            frames = [scene(t, True) for t in sensor.exposure(stamp)]
            displacement = np.array([rig.face(f)-f.base for f in frames])
            dv = float(np.mean([cam.project(rig.face(f))[1]-cam.project(f.base)[1] for f in frames]))
            truth = float(1000*displacement[:, 2].mean())
            estimate = aligned(reads, stamp)
            row = dict(i=i, height=h, aligned=estimate, truth=truth, shift=dv,
                       hold=None if last_change is None else i-last_change, seen={})
            for k, stream in enumerate(streams):
                image = stream.image(stamp, lambda t: scene(t, k))
                stream.index += 1
                for j, view in enumerate((image, shake(image, dv))):
                    name = CASES[2*k+j]
                    row['seen'][name] = observers[name].measure(view, estimate)
            rows.append(row)
        world.advance(i, sample['steps'])
    return rows


def main(index):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    tape = json.loads(subprocess.check_output(['node', 'scripts/continual/settling_replay.cjs', str(index)]))
    result = {mode: generate(index, tape, mode) for mode in ('fast', 'moved')}
    (ROOT/f'case-{index}.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(index, 'Python CPU', process_time()-start)


if __name__ == '__main__':
    main(int(sys.argv[1]))

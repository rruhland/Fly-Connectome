"""CL824. Simulation evaluator, using CL816 cameras and detector without modification."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import gzip
from math import sqrt
from hashlib import sha256
import json
import sys
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch

import numpy as np
from . import release_identity_images as source, release_identity as prior, support_witness as witness

ROOT = Path('artifacts/cl824_support_witness')
ORIGINAL = ('drop', 'retreat', 'occluded', 'nudge', 'hidden', 'swap10', 'swap30', 'swap50', 'swap70')
NEW = ('lost', 'reveal95', 'reveal140')
optics = source.scene.OPTICS


@dataclass(frozen=True)
class Frame(optics.Frame):
    second: np.ndarray | None = None


class Offer(source.Offer):
    def __init__(self, seed, kind):
        self.coast = kind == 'coast'
        self.lost = kind == 'lost' or self.coast
        self.reveal = int(kind[6:])/1000 if kind.startswith('reveal') else None
        if kind == 'show140':
            self.reveal = .140
            kind = 'drop'
        elif self.reveal:
            kind = 'swap10'
        super().__init__(seed, 'drop' if self.lost else kind)

    def deadline(self, kind):
        return None if self.coast or self.reveal else super().deadline(kind)

    def sample(self, t):
        if self.coast:
            t = min(t, sqrt(.100/4.905))
        f = super().sample(t)
        if self.lost and t > 0:
            return replace(f, fingers=None)
        if self.reveal and t >= self.reveal:
            return Frame(**vars(f), second=self.start)
        return f

    def paint(self, original):
        standard = super().paint(original)

        def draw(image, lens, rig, frame):
            standard(image, lens, rig, frame)
            if isinstance(frame, Frame):
                optics.polygon(image, lens.sphere(frame.second), (15, 126, 248))
        return draw


def generate(seed, kind, model, old):
    sides, frames, counts, references = [], [], [], []

    class Camera(source.separation.Images):
        def __init__(self, rig, sensor, seed, model):
            super().__init__(rig, sensor, seed, model)
            self.empty = optics.Stream(rig, sensor, False, seed+200000)

        def read(self, now, sample, overlay):
            if not references:
                references.append(self.empty.image(-1., lambda t: replace(sample(t), ball=None, fingers=None)))

            def record(k, t, image):
                overlay(k, t, image)
                frames.append((k, t, now, sha256(image.tobytes()).hexdigest()))

            for side, wrist in super().read(now, sample, record):
                sides.append(side['image'])
                counts.append(len(frames))
                yield side, wrist

    with patch.object(source, 'Offer', Offer), patch.object(source.separation, 'Images', Camera):
        row = source.generate(seed, kind, model)
    trace = row['trace']
    if old is not None:
        assert json.loads(json.dumps(row)) == old
    # Use only the delivered prefix through the old permission. Subsequent
    # camera events are retained for the separate visibility analysis.
    decision = prior.replay(json.loads(json.dumps(trace)))
    at = decision['grants']['either']
    evidence = stale = cut = None
    if at is not None:
        end = decision['frames']-1
        start = max(j for j in range(end+1) if trace[j]['new_lock'] is not None)
        args = (sides[start], sides[end], trace[start]['new_lock'])
        evidence = witness.inspect(references[0], *args)
        stale = witness.inspect(np.roll(references[0], 10, axis=1), *args)
        cut = counts[end]
    return dict(seed=seed, kind=kind, deadline=row['deadline'], base=at, cut=cut,
                evidence=evidence, stale=stale, empty=sha256(references[0].tobytes()).hexdigest(),
                frames=frames, new_trace=trace if old is None else None)


def worker(seed, kinds):
    start = process_time()
    import cv2
    cv2.setNumThreads(1)
    model = source.scene.sim.play.desk.residual.fit(source.scene.sim.play.desk.residual.pairs()[:4], False)
    data = json.loads(gzip.decompress((source.ROOT/'marks.json.gz').read_bytes()))
    old = {r['kind']: r for r in data['fresh'] if r['seed'] == seed}
    rows = [generate(seed, k, model, old.get(k)) for k in kinds]
    assert len({r['empty'] for r in rows}) == 1
    print(seed, 'CPU', process_time()-start, flush=True)
    return rows, process_time()-start


def main():
    if sys.argv[1:] == ['--diagnostic']:
        kinds, name = ('coast', 'show140'), 'diagnostic.json.gz'
    elif not sys.argv[1:]:
        kinds, name = ORIGINAL+NEW, 'evidence.json.gz'
    else:
        raise ValueError('Only --diagnostic is supported')
    start = perf_counter()
    with ProcessPoolExecutor(2) as pool:
        groups = list(pool.map(worker, range(81601, 81609), [kinds]*8))
    data = [r for group, _ in groups for r in group]
    raw = (json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n').encode()
    (ROOT/name).write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    print('Worker CPU', sum(cost for _, cost in groups), 'elapsed', perf_counter()-start)


if __name__ == '__main__':
    main()

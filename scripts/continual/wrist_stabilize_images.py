"""CL1810. Independent inspection of verified CL1808 streams and yaw challenges."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import wrist_motion_check_images as old, wrist_motion_check_yaw as turns
from . import wrist_stabilize_pixels as pixels
from .wrist_motion_check_images import replay

ROOT = Path('artifacts/cl1810_wrist_stabilize')
LOCK = '4871faa36122beea1c1e0e1c81fdee4367b8bea9fd342782ae15bb713ef544b9'
YAW = (*turns.CASES, *range(24, 28))


def observed(image, reference=None):
    start = perf_counter_ns()
    result = pixels.measure(image)
    result['ms'] = (perf_counter_ns()-start)*1.e-6
    result['digest'] = sha256(image.tobytes()).hexdigest()
    if reference is not None:
        assert result['digest'] == reference['digest']
        assert result['mark'] == reference['mark'] and result['extent'] == reference['extent']
    return result


def acquire(i):
    start = replay.cpu()
    protocol = ROOT/'PROTOCOL.md'
    assert replay.digest(protocol) == LOCK
    source = old.ROOT/f'images-{i}.json.gz'
    files = [Path(__file__), Path(pixels.__file__), Path(turns.__file__), Path(old.__file__),
             protocol, source, Path(replay.pixels.__file__)]
    series = replay.load(source)
    assert replay.pin(map(Path, series['pins'])) == series['pins']
    saved = {}
    if i in turns.CASES:
        path = old.ROOT/f'yaw-{i}.json.gz'
        files.append(path)
        saved = replay.load(path)['series']
    variants = (0, *turns.TURNS) if i in YAW else (0,)
    extra = {str(a): {} for a in variants}
    original = old.exposure

    def capture(stream, plain, sample, at, image, target, record, name):
        baseline = original(stream, plain, sample, at, image, target, record, name)
        stamp = str(record['stamp'])
        times = stream.sensor.exposure(at)
        for a in variants:
            if a and max(times) <= .15:
                continue
            source = turns.yaw(sample, a) if a else sample
            truth = baseline['found'] if not a else {}
            if a and saved:
                truth = saved[str(a)][stamp][name]['found']
            im = plain(stream, at, source) if a else image
            found = dict(genuine=observed(im, truth.get('genuine')))
            if target:
                center = source(float(np.mean(times))).ball
                for key, change in [
                    ('left', old.moved(source, -.04)), ('right', old.moved(source, .04)),
                    ('left20', old.moved(source, -.02)), ('right20', old.moved(source, .02)),
                    ('empty', replay.substitute(source, 'empty', None)),
                    ('still', replay.substitute(source, 'stationary', center)),
                ]:
                    found[key] = observed(plain(stream, at, change), truth.get(key))
            assert truth.keys() <= found.keys()
            extra[str(a)].setdefault(stamp, {})[name] = found
        return baseline

    with patch.object(old, 'exposure', capture):
        old.sample_case(i)
    assert set(extra['0']) == {str(x['stamp']) for x in series['series']}
    data = dict(seed=series['seed'], frames=extra, pins=replay.pin(files), cpu=replay.cpu()-start)
    replay.archive(ROOT/f'images-{i}.json.gz', data)
    print('extra', i, round(data['cpu'], 2), flush=True)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for index in range(*map(int, sys.argv[1:])):
        if not (ROOT/f'images-{index}.json.gz').exists():
            acquire(index)

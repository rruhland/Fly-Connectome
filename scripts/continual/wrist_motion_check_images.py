"""CL1808. Passive gripper optics with original control and image verification."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import wrist_streak_images as replay
from . import wrist_streak_component as detector

ROOT = Path('artifacts/cl1808_wrist_motion_check')
LOCK = '72237c457d633e1964994fb0784446fd6bbaa32df298aa2904ec8a84a9a9565d'
AGES = {'original': 0., 'late': .016}
KINDS = ('genuine', 'empty', 'still', 'left', 'right')


def measure(image):
    mark = detector.component(image)
    return dict(mark=mark, extent=replay.pixels.extent(image, mark),
                digest=sha256(image.tobytes()).hexdigest())


def moved(sample, dx):
    """Same world X displacement as CL1792, independently of the lens."""
    def at(t):
        f = sample(t)
        return replace(f, ball=None if f.ball is None else f.ball + np.array([dx, 0., 0.]))
    return at


def exposure(stream, plain, sample, at, image, target, old, name):
    found = dict(genuine=measure(image))
    assert old[name]['digest'] == found['genuine']['digest']
    times = stream.sensor.exposure(at)
    middle = float(np.mean(times))
    frame = sample(middle)
    camera = stream.rig.wrist(frame)
    if target:
        for kind, change in [
            ('empty', replay.substitute(sample, 'empty', None)),
            ('still', replay.substitute(sample, 'stationary', frame.ball)),
            ('left', moved(sample, -.040)), ('right', moved(sample, .040))
        ]:
            found[kind] = measure(plain(stream, at, change))
        if name == 'original':
            for k, key in [('empty', 'empty'), ('still', 'stationary')]:
                assert found[k]['digest'] == old['cases'][key]['digest']
    return dict(found=found, midpoint=middle, eye=camera.eye.tolist(), axes=camera.axes.tolist())


def sample_case(i):
    start = replay.cpu()
    protocol = ROOT/'PROTOCOL.md'
    assert replay.digest(protocol) == LOCK
    source = replay.ROOT/f'view-{i}.json.gz'
    old = replay.load(source)
    capture = replay.capture
    series = []

    @contextmanager
    def observe(host, targets, records):
        # Install after the original CL1788 observer so its stamps, detector
        # checks, image hashes and independent replay all stay in force.
        with capture(host, targets, records):
            class Observe(host.Images):
                def __init__(self, *args):
                    super().__init__(*args)
                    stream = self.streams[1]
                    render = stream.image
                    plain = type(stream).__mro__[-2].image
                    assert plain.__module__ == 'scripts.continual.desk_cameras'

                    def inspect(stamp, sample):
                        image = render(stamp, sample)
                        if stamp in records:
                            item = dict(stamp=stamp)
                            for name, delay in AGES.items():
                                at = stamp - delay
                                im = plain(stream, at, sample) if delay else image
                                item[name] = exposure(stream, plain, sample, at, im,
                                                      stamp in targets, records[stamp], name)
                            series.append(item)
                        return image
                    stream.image = inspect
            with patch.object(host, 'Images', Observe):
                yield

    with patch.object(replay, 'capture', observe):
        assert replay.acquire(i) == old
    assert [x['stamp'] for x in series] == [x['stamp'] for x in old['stream']]
    inputs = [Path(__file__), source, protocol, Path(detector.__file__), *map(Path, old['pins'])]
    payload = dict(seed=old['seed'], series=series, commands=old['commands'],
                   paired=old['paired'], pins=replay.pin(inputs))
    output = ROOT/f'images-{i}.json.gz'
    if output.exists():
        previous = replay.load(output)
        payload['cpu'] = previous['cpu']
    else:
        payload['cpu'] = replay.cpu()-start
    replay.archive(output, payload)
    print(i, len(series), round(replay.cpu()-start, 2), flush=True)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for index in range(*map(int, sys.argv[1:])):
        sample_case(index)

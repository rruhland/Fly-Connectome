"""CL1788. Replay the existing simulation, making passive copies of wrist exposures."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import wrist_streak_pixels as pixels

ROOT = Path('artifacts/cl1788_wrist_streak')
SOURCE = Path('artifacts/cl1784_travel_play')
PROTOCOL = 'd496c7f6d6a35396a7ca3c6e5271af0cdd2abeca0c454de100bd2eec1f7c37b5'
SHIFTS = dict(up=(0.,0.,.020), down=(0.,0.,-.020), left=(-.020,0.,0.), right=(.020,0.,0.))


def cpu():
    child = getrusage(RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def role(i):
    if i not in range(28):
        raise ValueError('Outside registered roster')
    return 'prior' if i < 24 else 'select'


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def pin(paths):
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}


def archive(path, obj):
    blob = (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',',':'))+'\n').encode()
    if path.exists():
        if gzip.decompress(path.read_bytes()) != blob:
            raise ValueError(f'Replay differs from {path}')
    else:
        with path.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))


def measure(tracker, stamp, image):
    mark = tracker.locate(stamp, image)
    return dict(ball=None if mark is None else list(mark), extent=pixels.extent(image, mark),
                digest=sha256(image.tobytes()).hexdigest())


def substitute(sample, name, center):
    """Renderer-only single exposure change. Keep camera, blade and fingers intact."""
    def at(t):
        f = sample(t)
        if name == 'empty':
            point = None
        elif name == 'stationary':
            point = center
        else:
            point = None if f.ball is None else f.ball + np.asarray(SHIFTS[name])
        return replace(f, ball=point)
    return at


@contextmanager
def capture(host, targets, records):
    """Each stream follows its own ordinary track. Distractors never affect either."""
    class Record(host.Images):
        def __init__(self, rig, sensor, seed, model):
            super().__init__(rig, sensor, seed, model)
            wrist = self.streams[1]
            render = wrist.image
            # The historically wrapped image method draws an age jitter.
            # Use its *realized* shutter for all forks, never redraw that jitter.
            plain = type(wrist).__mro__[-2].image
            assert plain.__module__ == 'scripts.continual.desk_cameras'
            delayed = deepcopy(wrist.track)

            def inspect(stamp, sample):
                im = render(stamp, sample)
                if stamp > max(targets):
                    return im
                assert stamp not in records
                original = measure(deepcopy(wrist.track), stamp, im)
                late = measure(delayed, stamp, plain(wrist, stamp-.016, sample))
                times = wrist.sensor.exposure(stamp)
                assert max(times) <= stamp
                cases = {}
                if stamp in targets:
                    assert np.array_equal(im, plain(wrist, stamp, sample))
                    middle = float(np.mean(times))
                    center = sample(middle).ball
                    for key in ('empty', 'stationary', *SHIFTS):
                        changed = plain(wrist, stamp, substitute(sample, key, center))
                        cases[key] = measure(deepcopy(wrist.track), stamp, changed)
                records[stamp] = dict(stamp=stamp, original=original, late=late, cases=cases,
                                      exposure=times.tolist())
                return im
            wrist.image = inspect
    with patch.object(host, 'Images', Record):
        yield


def acquire(i):
    from . import travel_play as study, host_delivery, desk_cameras, desk_marks, separation, dual_clock
    assert digest(ROOT/'PROTOCOL.md') == PROTOCOL
    mode = role(i)
    cost = SOURCE/f'cost-{mode}-{i}.json'
    path = SOURCE/f'{mode}-{i}.json.gz'
    info = json.loads(cost.read_bytes())
    assert pin(list(map(Path, info['pins']))) == info['pins']
    old, = load(path)
    targets = [d for d in old['detections'] if d['gate']['stamp'] >= .2][:3]
    assert len(targets) == 3
    selected = {d['wrist']['stamp'] for d in targets if d['wrist']}
    records, rows, log, receipts = {}, [], [], []

    def verify(destination, data):
        assert destination == path
        rows.extend(json.loads(json.dumps(data, allow_nan=False)))

    with (study.config(mode), study.trial.condition(i, mode, receipts, log) as ctx,
          capture(host_delivery, selected, records),
          patch.object(ctx.play.sim.play, 'save', verify)):
        ctx.play.generate(study.trial.group(i))
    assert rows == [old]
    assert log and json.loads(json.dumps(log)) == info['log']
    assert json.loads(json.dumps(receipts)) == info['receipts']
    assert selected <= records.keys()
    pairs = 0
    for f in old['detections']:
        w = f['wrist']
        if w and w['stamp'] <= max(selected):
            assert w['ball'] == records[w['stamp']]['original']['ball']
            pairs += 1
    files = [ROOT/'PROTOCOL.md', cost, path, Path(__file__),
             *(Path(m.__file__) for m in (pixels, study, study.trial, ctx.play, ctx.play.sim.play,
               desk_cameras, desk_marks, separation, dual_clock, host_delivery))]
    return dict(seed=old['seed'], pins=pin(files), paired=pairs, commands=len(old['trace']),
                stream=list(records.values()))


def main(start=0, end=28):
    import cv2
    cv2.setNumThreads(1)
    for i in range(start, end):
        obj = acquire(i)
        archive(ROOT/f'view-{i}.json.gz', obj)
        print(i, 'verified', obj['paired'], 'pairs. CPU seconds', round(cpu(),3), flush=True)


if __name__ == '__main__':
    main(*map(int, sys.argv[1:]))

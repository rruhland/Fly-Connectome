"""CL1810. Time verified genuine exposures from the six historical first changes."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import wrist_stabilize_pixels as pixels, wrist_stabilize as observer
from . import wrist_stabilize_score as score
from .wrist_stabilize_images import ROOT, replay, old, turns

ANGLES = (0, -6, 6)
REPEATS = 20


def capture(i, files):
    assert i in turns.CASES
    current = ROOT/f'images-{i}.json.gz'
    source = replay.SOURCE/f'prior-{i}.json.gz'
    records = Path('artifacts/cl1794_side_play')/f'checks-{i//4*4}.json.gz'
    files.extend((current, source, records))
    book, data = score.checked(records), score.checked(current)
    replacement = book['rows'][i%4]['moving']['marks'][0]
    old_case, = replay.load(source)
    j = next(k for k, sample in enumerate(old_case['detections'])
             if sample['gate']['stamp'] == replacement['stamp'])
    clip = old_case['detections'][:j+1]
    stamp = clip[-1]['wrist']['stamp']
    stored = {}
    original = old.exposure

    def inspect(stream, plain, sample, at, image, target, record, name):
        baseline = original(stream, plain, sample, at, image, target, record, name)
        if record['stamp'] == stamp:
            for angle in ANGLES:
                im = image if not angle else plain(stream, at, turns.yaw(sample, angle))
                stored[name, angle] = im.copy()
        return baseline

    with patch.object(old, 'exposure', inspect):
        old.sample_case(i)
    frames = []
    for age in old.AGES:
        for angle in ANGLES:
            packets = list(score.ordinary_packets(clip, data['frames'], angle, age))
            read, t, options = packets.pop()
            assert t == stamp and replacement['received'] == read
            history = []
            for _, u, items in packets:
                if u is not None and (not history or u > history[-1].stamp):
                    history.append(observer.Sample.read(u, items['genuine']))
            image = stored[age, angle]
            ref = options['genuine']
            assert sha256(image.tobytes()).hexdigest() == ref['digest']
            measured = pixels.measure(image)
            assert all(measured[k] == ref[k] for k in measured)
            expected = observer.evaluate(history, observer.Sample.read(t, measured), read)
            info = dict(seed=data['seed'], age=age, angle=angle, digest=ref['digest'],
                        correct=observer.passes(expected, 'tilt'),
                        slack=1000*(read-stamp), side_slack=1000*(read-replacement['stamp']),
                        side_ms=4.81+replacement['ms'])
            frames.append((info, image, history, t, read, expected))
    return frames


def benchmark(frames):
    records = [dict(frame[0], costs=[]) for frame in frames]
    rng = np.random.default_rng(1810)
    for _ in range(REPEATS):
        for idx in rng.permutation(len(frames)):
            _, im, earlier, stamp, read, expected = frames[idx]
            start = perf_counter_ns()
            item = pixels.measure(im)
            after_pixels = perf_counter_ns()
            result = observer.evaluate(earlier, observer.Sample.read(stamp, item), read)
            done = perf_counter_ns()
            assert result == expected
            records[idx]['costs'].append([(after_pixels-start)*1.e-6, (done-after_pixels)*1.e-6])
    return records


def stats(records):
    def percent(values):
        return np.percentile(values, [50, 95, 99, 100]).tolist()
    times = np.array([v for r in records for v in r['costs']])
    pairs = [(r, p+q) for r in records for p, q in r['costs']]
    return dict(n=len(pairs), pixels=percent(times[:, 0]), arithmetic=percent(times[:, 1]),
                full=percent(times.sum(axis=1)), over4=sum(t>4. for _, t in pairs),
                wrist_late=sum(t>r['slack'] for r, t in pairs),
                side_late=sum(r['side_ms']>r['side_slack'] for r, t in pairs),
                serial_late=sum(t+r['side_ms']>min(r['slack'],r['side_slack']) for r, t in pairs))


def run():
    import cv2
    cv2.setNumThreads(1)
    path = ROOT/'clock.json.gz'
    if path.exists():
        data = score.checked(path)
        assert data['stats'] == stats(data['rows'])
    else:
        start = replay.cpu()
        files = [Path(__file__), ROOT/'PROTOCOL.md', *(Path(m.__file__) for m in
                 (pixels, observer, score, old, turns, score.primary, observer.line))]
        frames = [x for i in turns.CASES for x in capture(i, files)]
        records = benchmark(frames)
        data = dict(rows=records, stats=stats(records), pins=replay.pin(files), cpu=replay.cpu()-start)
        replay.archive(path, data)
    print(data['stats'], round(data['cpu'], 2))


if __name__ == '__main__':
    run()

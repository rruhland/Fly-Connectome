"""CL1810 timing control. Label only inside the full positive mask bounding box."""
from math import hypot, pi, sqrt
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import numpy as np

from . import wrist_stabilize_clock as clock
from .wrist_stabilize_clock import ROOT, replay, observer, pixels, old

LOCK = '04451710119225720dee952c77b476c278a306b2275538fda0f0bfb2cefeae7a'


def measure(image):
    import cv2
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (6, 68, 70), (31, 255, 255))
    x0, y0, width, height = cv2.boundingRect(mask)
    missing = dict(mark=None, extent=None, slope=None)
    if width*height < 300:
        return missing
    positive = mask[y0:y0+height, x0:x0+width]
    _, labels, sizes, _ = cv2.connectedComponentsWithStats(positive, connectivity=8)
    areas = sizes[1:, cv2.CC_STAT_AREA]
    k = int(areas.argmax())+1
    x, y, w, h, area = map(int, sizes[k])
    if area < 300:
        return missing
    if np.count_nonzero(areas == area) > 1:
        return pixels.measure(image)
    v, u = np.nonzero(labels[y:y+h, x:x+w] == k)
    v, u = v+(y+y0), u+(x+x0)
    b, _, r = image[v, u].astype(float).T
    wt = np.maximum(0., r-b)
    if not wt.sum():
        return missing
    mark = [float(np.average(z, weights=wt)) for z in (u, v)] + [sqrt(area/pi)]
    a, b = u-mark[0], v-mark[1]
    delta = float(wt @ (b*b-a*a))
    xy = float(2*(wt @ (a*b)))
    return dict(mark=mark, extent=pixels.extent(image, mark),
                slope=xy/(delta+hypot(delta, xy)) if delta > 0. else None)


def verify(files):
    seen = []
    original = old.exposure

    def check(stream, plain, sample, at, image, target, record, name):
        baseline = original(stream, plain, sample, at, image, target, record, name)
        assert measure(image) == pixels.measure(image)
        seen.append(record[name]['digest'])
        return baseline

    with patch.object(old, 'exposure', check):
        frames = [frame for i in clock.turns.CASES for frame in clock.capture(i, files)]
    for _, image, *_ in frames:
        assert measure(image) == pixels.measure(image)
    return frames, seen


def benchmark(frames):
    records = {key:[dict(frame[0], costs=[], thread_ms=[]) for frame in frames]
               for key in ('full', 'crop')}
    rng = np.random.default_rng(1810)
    order = []
    for _ in range(clock.REPEATS):
        for idx in rng.permutation(len(frames)):
            _, im, earlier, stamp, read, expected = frames[idx]
            keys = ('full', 'crop') if rng.integers(2) else ('crop', 'full')
            order.append([int(idx), keys[0]])
            for key in keys:
                detector = measure if key == 'crop' else pixels.measure
                cpu = thread_time_ns()
                start = perf_counter_ns()
                item = detector(im)
                mid = perf_counter_ns()
                result = observer.evaluate(earlier, observer.Sample.read(stamp, item), read)
                end = perf_counter_ns()
                elapsed = thread_time_ns()-cpu
                assert expected == result
                records[key][idx]['costs'].append([(mid-start)*1.e-6, (end-mid)*1.e-6])
                records[key][idx]['thread_ms'].append(elapsed*1.e-6)
    return records, order


def stats(rows):
    thread = [t for r in rows for t in r['thread_ms']]
    return dict(clock.stats(rows), thread=np.percentile(thread, [50,95,99,100]).tolist())


def run():
    import cv2
    import os
    cv2.setNumThreads(1)
    path = ROOT/'crop.json.gz'
    if path.exists():
        data = clock.score.checked(path)
        assert data['stats'] == {k:stats(v) for k,v in data['rows'].items()}
    else:
        start = replay.cpu()
        protocol = ROOT/'CROP.md'
        assert replay.digest(protocol) == LOCK
        files = [Path(__file__), protocol, ROOT/'clock.json.gz',
                 *(Path(m.__file__) for m in (clock, old, clock.turns, pixels, observer))]
        frames, seen = verify(files)
        rows, order = benchmark(frames)
        data = dict(stats={k:stats(v) for k,v in rows.items()}, rows=rows, seen=seen, order=order,
                    cores=sorted(os.sched_getaffinity(0)), pins=replay.pin(files), cpu=replay.cpu()-start)
        replay.archive(path, data)
    print(data['stats'], round(data['cpu'], 2))


if __name__ == '__main__':
    run()

"""CL1808 follow-up. Extra yaw of a rigid gripper in the passive wrist render only."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import wrist_motion_check as score
from .wrist_motion_check_images import ROOT, AGES, replay, moved, measure

LOCK = '49bed77918ad95baeaaaeffe5c3bfd7fff59d1f8869cd4b15c0cd55be60c825b'
CASES = (4, 5, 6, 7, 22, 23)
TURNS = (-6, -3, 3, 6)


def yaw(sample, degrees):
    def at(t):
        f = sample(t)
        if t <= .15:
            return f
        anchor = sample(.15).base - np.array([0., .30, 0.])
        u = min(1., (t-.15)/.070)
        angle = np.radians(degrees)*.5*(1.-np.cos(np.pi*u))
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        return replace(f, base=anchor+r@(f.base-anchor), rotation=r@f.rotation)
    return at


def rerender(i):
    """Fork the validated exposure. No extra draw from the camera clock."""
    assert i in CASES and replay.digest(ROOT/'YAW.md') == LOCK
    start = replay.cpu()
    series = {str(a): {} for a in TURNS}
    original = score.images.exposure
    pivot = []

    def capture(stream, plain, sample, at, image, target, old, name):
        baseline = original(stream, plain, sample, at, image, target, old, name)
        times = stream.sensor.exposure(at)
        if max(times) <= .15:
            return baseline
        here = sample(.15).base
        if not pivot:
            pivot.append(here.copy())
        np.testing.assert_allclose(pivot[0], here, atol=1.e-10, rtol=0.)
        for turn in TURNS:
            source = yaw(sample, turn)
            camera = stream.rig.wrist(source(baseline['midpoint']))
            found = dict(genuine=measure(plain(stream, at, source)))
            if target:
                found['left'] = measure(plain(stream, at, moved(source, -.040)))
                found['right'] = measure(plain(stream, at, moved(source, .040)))
            item = dict(found=found, eye=camera.eye.tolist(), axes=camera.axes.tolist())
            series[str(turn)].setdefault(str(old['stamp']), {})[name] = item
        return baseline

    with patch.object(score.images, 'exposure', capture):
        score.images.sample_case(i)
    files = [Path(__file__), Path(score.images.__file__), ROOT/'YAW.md', ROOT/f'images-{i}.json.gz']
    obj = dict(i=i, origin=pivot[0].tolist(), series=series, pins=replay.pin(files))
    path = ROOT/f'yaw-{i}.json.gz'
    obj['cpu'] = replay.load(path)['cpu'] if path.exists() else replay.cpu()-start
    replay.archive(path, obj)


def evaluate():
    sources = [Path(__file__), Path(score.__file__), ROOT/'results.json.gz', ROOT/'YAW.md']
    main = replay.load(ROOT/'results.json.gz')
    rows = []
    seconds = 0.
    for i in CASES:
        src = ROOT/f'yaw-{i}.json.gz'
        base = ROOT/f'images-{i}.json.gz'
        ref = replay.SOURCE/f'prior-{i}.json.gz'
        sources.extend([src, base, ref])
        altered = replay.load(src)
        assert replay.pin(map(Path, altered['pins'])) == altered['pins']
        seconds += altered['cpu']
        old, = replay.load(ref)
        views = replay.load(base)['series']
        end = next(j for j, d in enumerate(old['detections']) if d['gate']['stamp'] >= .200)+3
        clip = old['detections'][:end]
        first = next(d['wrist']['stamp'] for d in clip if d['wrist'])
        for age in AGES:
            expected = {r['j']:r for r in main['rows'] if r['age'] == age and
                        r['seed'] == old['seed'] and r['group'] == 'blank'}
            for turn in (0, *TURNS):
                extra = altered['series'].get(str(turn), {})
                frames = {v['stamp']: dict(v, **extra.get(str(v['stamp']), {})) for v in views}
                events = list(score.watch(score.paired(clip, frames, age)))[-3:]
                for j, label in expected.items():
                    obs = events[j]
                    if turn == 0:
                        assert obs['decisions'] == label['decisions']
                    assert obs['wrist'] == label['wrist'] and obs['fresh']
                    current = frames[obs['wrist']][age]
                    pose = score.pose_change(frames[first][age], current)
                    rows.append(dict(angle=turn, seed=old['seed'], j=j, age=age, **pose, **obs))
    stats = {}
    for age in AGES:
        group = [r for r in rows if r['age'] == age]
        stats[age] = {}
        for turn in (0, *TURNS):
            panel = [r for r in group if r['angle'] == turn]
            keep, wrong = [], []
            assert len(panel) == 8
            for r in panel:
                prior, = [x for x in main['rows'] if (x['seed'], x['j'], x['age']) ==
                          (r['seed'], r['j'], r['age'])]
                assert prior['side']['color'] == ['genuine', 'left', 'right']
                for k in set(prior['side']['color']).intersection(r['decisions']['local']):
                    item = [r['seed'], r['j']]
                    if k == 'genuine':
                        keep.append(item)
                    else:
                        wrong.append(item+[k])
            stats[age][str(turn)] = dict(first=sum(j == 1 for _, j in keep),
                                         kept=sorted(keep), coherent=sorted(wrong))
    return dict(rows=rows, stats=stats, pins=replay.pin(sources), cpu=seconds)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    for index in CASES:
        if not (ROOT/f'yaw-{index}.json.gz').exists():
            rerender(index)
    start = replay.cpu()
    data = evaluate()
    path = ROOT/'yaw.json.gz'
    data['cpu'] = replay.load(path)['cpu'] if path.exists() else data['cpu'] + replay.cpu()-start
    replay.archive(path, data)
    print(data['stats'], round(data['cpu'], 2))

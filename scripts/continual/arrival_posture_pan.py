"""CL1542. Static intermediate pan challenge at the same long-arm posture."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arrival_posture_delivery as check
from .arrival_posture_delivery import setup, ROOT, POSES, view


def main():
    import cv2
    from . import paired_lift_prefix, release_learning
    cv2.setNumThreads(1)
    files = [Path(__file__), Path(check.__file__), ROOT/'PAN.md', POSES, ROOT/'results.json']
    data = json.loads(gzip.decompress(POSES.read_bytes()))
    cases = json.loads((ROOT/'results.json').read_bytes())['rows']
    station = setup.Station()
    rows = []
    for delta in range(-65, 66):
        q = setup.READY.copy()
        q[0] += np.deg2rad(delta)
        q[1:4] = np.deg2rad([75, -75, 0])
        assert np.min(np.minimum(q-station.limits[:, 0], station.limits[:, 1]-q)) >= 34*setup.TICK
        pose = station.inspect(q)
        center = np.asarray(pose['center'])
        direction = np.array([np.sin(q[0]), np.cos(q[0]), 0.])
        checks = []
        for g, case in enumerate(cases):
            side, wrist = map(check.lens, data['cameras'][g])
            ix = case['period']-6+3
            margin = setup.sightline(side, center, direction)
            inside = min(np.min(margin[:3]), margin[ix], min(data['wrist'][g]))
            entry = dict(inside=float(inside), ok=False)
            if inside >= 0 and pose['usable']:
                class Pair(view.Rig):
                    def table(self):
                        return side
                s, c = np.sin(q[0]), np.cos(q[0])
                basis = np.array([[c, s, 0], [-s, c, 0], [0., 0., 1.]])
                for key, at in [('empty', None), ('held', center+basis@[0, setup.OFFSET, .235])]:
                    frame = view.Frame(at, center, basis)
                    stream = view.Stream(Pair(), view.Sensor(), False, case['seed'])
                    marks = stream.read(0., lambda _: frame)
                    entry[key] = marks['face'] is not None
                    if at is not None:
                        entry['ball'] = bool(marks['ball'] is not None)
                entry['ok'] = entry['empty'] and entry['held'] and entry['ball']
            checks.append(entry)
        rows.append(dict(pan=delta, pose=pose, checks=checks))
    routes = {}
    for g in range(4):
        passing = [r for r in rows if r['checks'][g]['ok']]
        if passing:
            chosen = min(passing, key=lambda r: abs(r['pan']))
            routes[g] = dict(pan=chosen['pan'], **setup.route(station, np.array(chosen['pose']['q'])))
        print(g, sum('empty' in r['checks'][g] for r in rows), [r['pan'] for r in passing], flush=True)
    station.arena.close()
    with (ROOT/'pan.json').open('x') as f:
        json.dump(dict(rows=rows, routes=routes, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()

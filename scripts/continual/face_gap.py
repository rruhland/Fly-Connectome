"""Estimate missing fixed-camera paddle centers in numeric Ready logs, offline."""
import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from .paddle_future import number, unpack

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl1284_face_gap/prior.json'
DIM = 32
NOTICE = ('Offline pixels only. The gap score hides visible centers. Naturally missing '
          'centers have no score. This does not measure contact or authorize motion.')


class Map:
    def __init__(self, prior):
        self.a = 8*np.eye(DIM)
        self.b = 8*np.array(prior, dtype=float)
        if self.b.shape != (DIM, 2) or not np.isfinite(self.b).all():
            raise ValueError('Invalid image prior')

    def learn(self, x, y):
        self.a += np.outer(x, x)
        self.b += np.outer(x, y)

    def weights(self):
        return np.linalg.solve(self.a, self.b)


def observations(data):
    # Share the v3 validation, including encoder, delivery and exposure ordering.
    raw = unpack(data)
    if raw is None:
        return None
    start = data['active']
    reads = []
    active = (r for r in data['exchanges'] if r['sampled'] >= start)
    for (t, pitch), r in zip(raw[0], active, strict=True):
        side = [number(r['ref'][j]) for j in (0, 4)]
        if max(map(abs, side)) > 2*np.pi:
            raise ValueError('Expected references in radians')
        reads.append((t, np.r_[pitch, np.rad2deg(side)]))
    frames = []
    for s, m in zip(data['samples'], data['marks'], strict=True):
        center = None
        if m[0] is not None:
            center = np.array([number(m[0][j]) for j in (0, 1)])
            if not 0 <= center[0] < 640:
                raise ValueError('Expected 640 x 480 desk image')
        frames.append((s['sampled']-start, s['stamp']-start, center))
    return reads, frames


def features(times, poses, now, stamp):
    # Never interpolate using a sample that had not arrived at frame delivery.
    end = bisect_right(times, now)
    if end == 0 or now-times[end-1] > .050 or now-stamp > .100:
        return None
    history = []
    for j in range(4):
        t = max(0., stamp-j/30)
        i = bisect_right(times, t, hi=end)-1
        if i < 0 or t-times[i] > .050:
            return None
        a = poses[i].copy()
        if i+1 < end:
            delay = times[i+1]-times[i]
            if delay > .050:
                return None
            a += (poses[i+1]-a)*((t-times[i])/delay)
        history.append(a-poses[0])
    return np.r_[history[0]/2, -np.diff(history, axis=0).ravel()]


def gap(j):
    return (.100, .360) if j % 2 == 0 else (.320, .580)


class Session:
    def __init__(self, prior):
        self.prior = np.asarray(prior)
        self.online = Map(prior)
        self.cold = Map(np.zeros_like(prior))

    def models(self, origin):
        return dict(reset=Map(self.prior), online=self.online, cold=self.cold)

    def drop(self, data, mask=None):
        raw = observations(data)
        if raw is None:
            return dict(state='inactive', events=[])
        reads, frames = raw
        held = [c for now, t, c in frames if now <= 0 and t >= -.30 and c is not None]
        if len(held) < 3:
            return dict(state='missing rest view', events=[])
        origin = np.median(held, axis=0)
        models = self.models(origin)
        times, poses = zip(*reads)
        events, eye = [], []
        for now, t, center in frames:
            hidden = mask is not None and mask[0] <= round(t, 9) < mask[1]
            measurement = None if hidden else center
            if t > .600000001:
                break
            if t > 0:
                x = features(times, poses, now, t)
                prediction = {}
                if x is not None:
                    last, c = eye[-1]
                    linear = c
                    if len(eye) >= 2:
                        prev, p = eye[-2]
                        if .008 <= last-prev <= .085:
                            linear = c+(c-p)*((t-last)/(last-prev))
                    prediction = dict(hold=c, linear=linear, frozen=origin+x@self.prior)
                    prediction.update({k:origin+x@m.weights() for k,m in models.items()})
                    if measurement is not None:
                        for model in models.values():
                            model.learn(x, measurement-origin)
                # Withheld labels enter only this scoring record.
                events.append(dict(stamp=t, delivery=now, hidden=hidden,
                                   target=None if center is None else center.tolist(),
                                   estimate={k:a.tolist() for k,a in prediction.items()}))
            if measurement is not None:
                eye.append((t, measurement))
        return dict(state='processed', origin=origin.tolist(), events=events)


def grade(events):
    scored = [r for r in events if r['estimate'] and r['target'] is not None]
    error = {}
    if scored:
        for key in scored[0]['estimate']:
            distances = [np.linalg.norm(np.subtract(r['estimate'][key], r['target'])) for r in scored]
            error[key] = float(np.mean(distances))
    return dict(offered=len(events), predicted=sum(bool(r['estimate']) for r in events),
                scored=len(scored), mean=error)


def review(paths):
    prior = json.loads(PRIOR.read_text())
    actual, stress = Session(prior), Session(prior)
    drops = []
    previous = None
    for j, path in enumerate(paths):
        data = json.loads(path.read_bytes())
        if data.get('active') is not None:
            start = number(data['active'])
            if previous is not None and start <= previous:
                raise ValueError('Use unique drops in order from one clock session')
            previous = start
        trial = actual.drop(data)
        hidden = stress.drop(data, gap(j))
        missing = [r for r in trial['events'] if r['target'] is None]
        drops.append(dict(name=path.name, state=trial['state'], missing=missing,
                          gap_seconds=gap(j), score=grade([r for r in hidden['events'] if r['hidden']])))
    return drops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+', help='Ready drops folder or ordered v3 JSON logs')
    parser.add_argument('--json', action='store_true', help='Include estimates at naturally missing centers')
    args = parser.parse_args()
    try:
        paths = args.paths
        if len(paths) == 1 and paths[0].is_dir():
            paths = sorted(paths[0].glob('*.json'))
        if not paths:
            raise ValueError('No drop logs found')
        drops = review(paths)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE, drops=drops), allow_nan=False))
        return
    print(NOTICE)
    print('Mean distance in pixels. Gap shows graded / offered. Missing shows estimated / missing.')
    print('File                           Gap   Missing      Hold    Frozen     Reset    Online')
    for d in drops:
        g = d['score']
        gap_count = f"{g['scored']}/{g['offered']}"
        missing = grade(d['missing'])
        filled = f"{missing['predicted']}/{missing['offered']}"
        values = ' '.join(f"{g['mean'][k]:9.2f}" for k in ('hold','frozen','reset','online')) if g['mean'] else 'unscored'
        print(f"{d['name']:<26} {gap_count:>7} {filled:>8} {values if d['state']=='processed' else d['state']}")


if __name__=='__main__':
    main()

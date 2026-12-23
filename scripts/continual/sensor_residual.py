"""CL713. Conditional synthetic measurement errors, outside the learner."""
import json
import math
from pathlib import Path
from time import process_time
import numpy as np
from . import desk_camera_score as source

ROOT = Path('artifacts/cl713_sensor_residual')
MODES = ('local', 'constant', 'reverse', 'raw')


class History:
    """Only current and previously emitted raw detector data are available."""
    def __init__(self):
        self.first = self.last = None

    def observe(self, stamp, gap, ratio):
        if gap is None or ratio is None:
            self.last = None
            return None
        if self.first is None:
            self.first = gap
        speed = 0.
        if self.last is not None:
            time, prev = self.last
            if stamp <= time:
                raise ValueError('Reordered measurement')
            if stamp-time <= .085:
                speed = (gap-prev)/(stamp-time)
        self.last = stamp, gap
        return np.array([speed/35., abs(speed)/22., gap/4., (gap-self.first)/5., (ratio-1.)/.075])


class SensorError:
    """Learn systematic log scale error and expected wrist visibility."""
    def __init__(self, features, errors):
        self.x = np.asarray(features)
        self.y = np.asarray(errors)
        if self.x.shape != (len(self.y), 5) or self.y.shape != (len(self.x), 2) or len(self.x) < 5:
            raise ValueError('Invalid fitting set')

    def predict(self, mode, x, ratio, wrist):
        if mode == 'raw' or x is None:
            return ratio, float(wrist)
        if mode == 'constant':
            log_change, p = self.y.mean(axis=0)
        else:
            distance = np.sum((self.x-x)**2, axis=1)
            indices = np.argsort(distance, kind='stable')[:5]
            weights = 1./(.04+distance[indices])
            log_change, p = np.average(self.y[indices], axis=0, weights=weights)
        return ratio*math.exp(log_change), float(p) if wrist else 0.


def pairs():
    model = json.loads((source.ROOT/'fast.json').read_text())
    actual = source.rows('optical')
    groups = []
    for i, simulated in enumerate(model['frames'], 51):
        rows = []
        history = History()
        for view, record in zip(simulated, (r for r in actual if int(r['id']) == i), strict=True):
            assert view['frame'] == float(record['frame_ms'])/1000
            assert view['read'] == float(record['read_ms'])/1000
            x = history.observe(view['frame'], view['gap'], view['ratio'])
            rows.append((x, view, source.number(record['ball_radius_ratio']), int(record['wrist'])))
        groups.append(rows)
    return groups


def fit(groups, reverse):
    features, labels = [], []
    for rows in groups:
        targets = []
        for x, view, truth, visible in rows:
            if x is not None and truth is not None:
                features.append(x)
                targets.append([math.log(truth/view['ratio']), visible])
        labels.extend(targets[::-1] if reverse else targets)
    return SensorError(features, labels)


def evaluate(rows, mode, model):
    predicted, real = [], []
    losses = dict(early=[], later=[], before=[], wrist=[])
    invalid = 0
    for x, view, radius, wrist in rows:
        estimate, probability = model.predict(mode, x, view['ratio'], view['wrist'])
        assert view['wrist'] or not probability
        assert (estimate is None) == (view['ratio'] is None)
        invalid += x is None
        losses['wrist'].append((probability-wrist)**2)
        t = view['read']
        if radius is not None and estimate is not None:
            losses['before' if t < 0 else 'early' if t < .15 else 'later'].append(abs(estimate-radius))
        predicted.append(estimate)
        real.append(radius)
    def large(seq, before):
        return any((v or 0.) > 1.45 and (row['read'] < 0 if before else 0 <= row['read'] < .15)
                   for v, (_, row, _, _) in zip(seq, rows))
    return dict(mae={k: float(np.mean(v)) for k, v in losses.items() if k != 'wrist'},
                wrist=float(np.mean(losses['wrist'])), count={k: len(v) for k, v in losses.items()},
                missing=invalid, before=int(large(predicted, True)), large=int(large(predicted, False)),
                observed=int(large(real, False)), expected_before=int(large(real, True)),
                early_predictions=[v for v, (_, r, _, _) in zip(predicted, rows) if 0 <= r['read'] < .15])


def score(results):
    out = {}
    def values(mode, key):
        return np.asarray([a['mae'][key] if key in a['mae'] else a[key] for a in results[mode]])
    for mode in MODES:
        out[mode] = {k: float(np.mean(values(mode, k))) for k in ('early', 'before', 'later', 'wrist')}
        for k in ('before', 'large', 'observed', 'expected_before'):
            out[mode][k+'_attempts'] = sum(a[k] for a in results[mode])
    tests = {}
    for key, margin in [('early', .20), ('wrist', .10)]:
        for other in MODES[1:]:
            b = values(other, key)
            diff = b-values('local', key)
            robust = float(diff.sum()-max(0., diff.max()))
            tests[key+'_'+other] = dict(without_best=robust, gains=int(sum(diff>0)), losses=int(sum(diff<0)),
                   passed=bool(diff.mean() >= margin*b.mean() and robust>0))
    local = out['local']
    radius = (all(tests['early_'+k]['passed'] for k in MODES[1:]) and
              abs(local['large_attempts']-local['observed_attempts']) <= 1 and
              local['before_attempts'] <= local['expected_before_attempts'])
    return dict(summary=out, tests=tests, radius_pass=radius,
                wrist_pass=all(tests['wrist_'+k]['passed'] for k in MODES[1:]))


def main():
    start = process_time()
    groups = pairs()
    assert len(groups) == 8
    model, reverse = (fit(groups[:4], r) for r in (False, True))
    results = {mode: [evaluate(g, mode, reverse if mode == 'reverse' else model)
                      for g in groups[4:]] for mode in MODES}
    scores = score(results)
    print(scores)
    print('cpu', process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(dict(**scores, rows=results, training=len(model.x)),
                                                  allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()

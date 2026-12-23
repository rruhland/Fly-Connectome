"""CL716. Forecast against read time, with outcomes learned from delayed images."""
from hashlib import sha256
import json
import numpy as np
from .settling_switch import ROOT, CASES

METHODS = ('online', 'frozen', 'reset', 'encoder', 'persist', 'zero')


class Regression:
    def __init__(self):
        self.a = np.eye(9)*2.
        self.b = np.zeros(9)

    def predict(self, x):
        return float(x @ np.linalg.solve(self.a, self.b))

    def update(self, x, y):
        self.a += np.outer(x, x)
        self.b += x*y


def interpolate(points, t):
    if not points or t < points[0][0] or t > points[-1][0]:
        return None
    i = next(j for j, (stamp, _) in enumerate(points) if stamp >= t)
    if points[i][0] == t:
        return points[i][1]
    if points[i][0]-points[i-1][0] > .080:
        return None
    return float(np.interp(t, *zip(*points[i-1:i+1], strict=True)))


def run(reads, images, models, freeze):
    """Explicit read-only inputs. No scored truth, motion identity or future target."""
    models['reset'] = Regression()
    points, pending, reports = [], [], []
    heights = [0.]*4
    target = 0.
    j = updated = 0
    for read in reads:
        t = read['t']
        while j < len(images) and images[j][0] <= t:
            when, stamp, z = images[j]
            assert stamp <= when
            if z is not None:
                assert not points or points[-1][0] < stamp
                points.append((stamp, z))
            j += 1
        while pending and points and pending[0][0]+.1 <= points[-1][0]:
            start, features = pending.pop(0)
            a, b = (interpolate(points, start+delta) for delta in (2/30, .1))
            if a is None or b is None:
                continue
            for k, model in models.items():
                if k != 'frozen' or not freeze:
                    model.update(features[k], 30*(b-a))
            updated += 1
        heights.append(read['h'])
        base = np.r_[np.diff(heights[-5:]), read['target']-read['h'], read['target']-target]
        target = read['target']
        if (len(points)<3 or t-points[-1][0]>.120 or
                max(np.diff([p[0] for p in points[-3:]]))>.080):
            reports.append(None)
            continue
        v = (points[-1][1]-points[-2][1])/(points[-1][0]-points[-2][0])
        x = np.r_[base, [p[1] for p in points[-3:]]]
        inputs = {k: (np.r_[base, 0., 0., 0.] if k == 'encoder' else x) for k in models}
        reports.append(dict(zero=0., persist=v,
                            **{k: m.predict(inputs[k]) for k, m in models.items()}))
        pending.append((t, inputs))
    return reports, updated


def roll(records, case):
    models = {k: Regression() for k in METHODS[:4]}
    rows, labels = [], []
    issued = sha256()
    for ix, record in enumerate(records):
        images = [(r['available'], r['exposure'], r['seen'][case]['corrected'] if r['seen'][case] else None)
                  for r in record['views']]
        predictions, updated = run(record['reads'], images, models, ix>=2)
        issued.update(json.dumps(predictions, sort_keys=True, allow_nan=False).encode())
        labels.append(updated)
        for j, (value, y) in enumerate(zip(predictions, record['truth'], strict=True)):
            if y is not None:
                rows.append(dict(ix=ix, j=j, guess=value, y=(0. if case=='rigid' else y)))
    def stats(group, early=False):
        subset = [r for r in rows if r['ix'] in group and (not early or r['j']<5)]
        ok = [r for r in subset if r['guess'] is not None]
        def mean(k):
            errors = [np.mean([abs(r['guess'][k]-r['y']) for r in ok if r['ix']==i])
                      for i in group if any(r['ix']==i for r in ok)]
            return float(np.mean(errors)) if errors else None
        return dict(n=len(ok), total=len(subset), coverage=len(ok)/len(subset),
                    **{k: mean(k) for k in METHODS})
    test = set(range(2, 8))
    return dict(predictions_digest=issued.hexdigest(), trials=[stats([i]) for i in range(8)], labels=labels, start=stats(range(2)),
                changed=stats(range(2,6)), restored=stats(range(6,8)), test=stats(test),
                early=stats(test, True), omit=[stats(test-{i}) for i in sorted(test)])


def main():
    paths = [ROOT/f'case-{i}.json' for i in range(51, 59)]
    records = [json.loads(p.read_text()) for p in paths]
    groups = {case: roll(records, case) for case in CASES}
    coverage = all(g[k]['coverage']>=.85 for g in groups.values() for k in ('start','changed','restored'))
    rigid = groups['rigid']['test']['online']<10
    def check(group):
        s = group['test']
        def beats(row, factor):
            return row['online'] < factor*min(row['zero'], row['encoder'])
        forecast = beats(s, .90) and all(beats(row, 1.) for row in group['omit'])
        benefit = s['online'] < .95*min(s['reset'], s['frozen'])
        return dict(forecast=forecast, incremental=benefit, keep=coverage and rigid and forecast)
    checks = {k: check(groups[k]) for k in ('both', 'flex')}
    result = dict(coverage=coverage, rigid=rigid, checks=checks, groups=groups,
                  hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths})
    for case, g in groups.items():
        for k in ('start','changed','restored','test','early'):
            print(case, k, ' '.join(f'{name} {v:.2f}' for name, v in g[k].items()))
        print('labels',g['labels'])
    print('coverage', coverage, 'rigid', rigid, checks)
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()

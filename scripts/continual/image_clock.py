"""CL768. Infer exposure age from causal displacement errors on archived motion."""
from collections import deque
import gzip
from hashlib import sha256
import json
from math import exp, floor, inf
from pathlib import Path
from statistics import mean, median
from time import process_time

ROOT = Path('artifacts/cl768_image_clock')
STUDIES = ('cl759_tool_prior', 'cl761_common_lift', 'cl762_rebound_switch')
PRIOR = Path('artifacts/cl758_table_tool/prior.json')
RISE = Path('artifacts/cl764_early_rise/results.json')
STEP = 360 / 4096
# Height derivative at Ready in mm per degree from CL743.
LEVER = (-4.935509953355506, -5.402940663393266, -4.153562072358399)
AGES = (40, 60)
CONTROLS = ('simple', 'frozen', 'broken')
CUTS = ('second167', 'second100', 'third167', 'third100', 'last')


class ImageClock:
    """Receive one synchronous encoder read and zero or more delivered face marks."""

    def __init__(self, filters, delay=0):
        self.filters = filters
        self.delay = delay
        self.z = []
        self.first = None
        self.stamp = -inf
        self.radii = []
        self.recent = deque(maxlen=2)
        self.cost = [0.] * (len(filters) * len(AGES))

    def height(self, x):
        if x <= 0:
            return self.z[0]
        i = floor(x)
        return self.z[i] + (x - i) * (self.z[i+1] - self.z[i])

    def predictions(self, stamp):
        for age in AGES:
            j = (stamp - self.first - age / 1000) * 30 - self.delay
            z = [self.height(j - k) for k in range(9)]
            changes = [a-b for a, b in zip(z, z[1:])]
            for coefs in self.filters:
                yield z[0] + sum(c*d for c, d in zip(coefs, changes, strict=True))

    def read(self, now, counts, frames):
        if self.first is None:
            self.first = now
        if abs((now - self.first) * 30 - len(self.z)) > 1e-7:
            raise ValueError('Encoder clock mismatch')
        self.z.append(STEP * sum(g*c for g, c in zip(LEVER, counts, strict=True)))
        for stamp, face in frames:
            if not self.stamp < stamp <= now - .009 + 1e-10:
                raise ValueError('Out of order or unavailable mark')
            if stamp - self.stamp > .085 or not face:
                self.recent.clear()
            self.stamp = stamp
            if not face:
                continue
            if len(self.radii) < 5:
                self.radii.append(face[2])
                continue
            heights = list(self.predictions(stamp))
            if len(self.recent) == 2:
                y, old = self.recent[0]
                seen = (y - face[1]) * 76 / median(self.radii)
                for i, (h, prev) in enumerate(zip(heights, old, strict=True)):
                    error = (seen - (h - prev)) / 1.5
                    self.cost[i] = .98 * self.cost[i] + .5 * min(16, error**2)
            self.recent.append((face[1], heights))

        best = min(self.cost)
        weights = [exp(best-c) for c in self.cost]
        return AGES[0] + (AGES[1]-AGES[0]) * sum(weights[len(self.filters):]) / sum(weights)


def public(trace):
    for x in trace:
        if x['i'] >= 60:
            break
        counts = tuple(floor(a / STEP + .5) for a in x['measured'][1:4])
        yield x['i'] / 30, counts, x['obs']['frames']


def predict(stream, prior):
    clocks = dict(online=ImageClock(prior), simple=ImageClock([[0.]*8]),
                  broken=ImageClock(prior, delay=4))
    return {now: dict(frozen=50., **{k: c.read(now, q, frames) for k, c in clocks.items()})
            for now, q, frames in stream}


def grade(row, estimates, study, rise):
    # Grading starts here. The estimator has already committed its predictions.
    truth = {'roll': 40, 'slow': 60}[row['mode']]
    scores = {}
    for key, index in [('second', 1), ('third', 2)]:
        if index < len(row['contacts']):
            contact = row['contacts'][index]['time']
            for lead in (167, 100):
                cutoff = contact - lead / 1000
                t = max(x for x in estimates if x <= cutoff + 1.e-10)
                scores[key + str(lead)] = dict(at=t, **estimates[t])
    scores['last'] = dict(at=max(estimates), **estimates[max(estimates)])
    out = dict(study=study, role=row['role'], seed=row['seed'], flex=row['flex'],
               sign=row['sign'], age=truth, age_ms=scores)
    if study == 'cl762':
        out['level'] = row['level']
        ref = rise[row['seed'], row['flex'], row['level']]
        assert ref['actual'] == row['contacts'][2]['time']
        for k in ('one', 'two'):
            p = ref['prediction'][k]
            if p['time'] is None:
                continue
            # Only replace the final one-frame timestamp offset in CL764.
            errors = dict(original=1000*(p['time'] - ref['actual']))
            for method, age in dict(oracle=truth, **estimates[p['at']]).items():
                errors[method] = errors['original'] + 1000/30 - age
            out[k] = dict(at=p['at'], lead_ms=1000*(ref['actual'] - p['at']), error_ms=errors)
    return out


def age_score(rows, key):
    valid = [r for r in rows if key in r['age_ms']]
    result = dict(n=len(valid), missing=len(rows)-len(valid))
    for method in ('online', *CONTROLS):
        errors = [abs(r['age_ms'][key][method] - r['age']) for r in valid]
        result[method] = dict(mae=mean(errors), within5=sum(e <= 5 for e in errors))
    return result


def comparison(rows, method):
    delta = []
    for r in rows:
        a = r['age_ms']['third167']
        delta.append(abs(a[method]-r['age']) - abs(a['online']-r['age']))
    seeds = [r['seed'] for r in rows]
    flex = [r['flex'] for r in rows]
    def split(labels):
        return {str(x): mean(v for l, v in zip(labels, delta) if x == l) for x in sorted(set(labels))}
    by_seed = split(seeds)
    by_blade = split(flex)
    worst = min(mean(x for t, x in zip(seeds, delta) if t != s) for s in set(seeds))
    base = age_score(rows, 'third167')[method]['mae']
    return dict(gains=sum(d > 1.e-9 for d in delta), losses=sum(d < -1.e-9 for d in delta),
                by_seed=by_seed, by_blade=by_blade, worst_omission=worst,
                passed=mean(delta) >= .1*base and min(by_blade.values()) > 0 and worst > 0)


def forecast_score(rows, key):
    valid = [r[key] for r in rows if key in r]
    leads = [v['lead_ms'] for v in valid]
    result = dict(n=len(valid), missing=len(rows)-len(valid), median_lead=median(leads),
                  by100=sum(v >= 100-1.e-7 for v in leads), by167=sum(v >= 167-1.e-7 for v in leads))
    for method in valid[0]['error_ms']:
        e = [v['error_ms'][method] for v in valid]
        result[method] = dict(mae=mean(map(abs, e)), median_abs=median(map(abs, e)), bias=median(e))
    return result


def evaluate():
    hashes, records = {}, []

    def checked(p, digest):
        data = p.read_bytes()
        hashes[str(p)] = sha256(data).hexdigest()
        assert hashes[str(p)] == digest
        return data

    prior = json.loads(checked(PRIOR, 'c2e632cea82c7c73c16021ecc46da25efd2336decd8254a0c5943ce5cf713f11'))
    series = json.loads(checked(RISE, '6f5692430b16e95ebd8332f458cdd9b2645ecfc9ea6ac7ca99bec08fbf8b1c05'))
    rise = {(r['seed'], r['flex'], r['level']): r for r in series['records']}
    for study in STUDIES:
        meta = json.loads((Path('artifacts') / study / 'results.json').read_text())
        for path, digest in meta['hashes'].items():
            for row in json.loads(gzip.decompress(checked(Path(path), digest))):
                estimates = predict(public(row['trace']), prior)
                records.append(grade(row, estimates, study[:5], rise))

    primary = [r for r in records if r['study'] == 'cl762']
    assert len(primary) == len(rise) == 48 and len(records) == 240
    groups = dict(primary=primary)
    for tag in ('age', 'sign', 'flex', 'level'):
        for x in sorted({r[tag] for r in primary}):
            groups[f'{tag}_{x}'] = [r for r in primary if r[tag] == x]
    # Inspect whether flex mimics a slower camera within each setting.
    for age in AGES:
        for flex in (True, False):
            groups[f'age_{age}_flex_{flex}'] = [r for r in primary if r['age'] == age and r['flex'] == flex]
    for study in ('cl759', 'cl761'):
        rows = [r for r in records if r['study'] == study]
        for role in sorted({r['role'] for r in rows}):
            groups[f'{study}_{role}'] = [r for r in rows if r['role'] == role]
    scores = {k: {cut: age_score(rows, cut) for cut in CUTS} for k, rows in groups.items()}
    comparisons = {k: comparison(primary, k) for k in CONTROLS}
    return dict(passed=all(c['passed'] for c in comparisons.values()), scores=scores,
                comparisons=comparisons, forecasts={k: forecast_score(primary, k) for k in ('one', 'two')},
                hashes=hashes, records=records)


if __name__ == '__main__':
    start = process_time()
    report = evaluate()
    (ROOT/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(report['passed'], report['scores']['primary'], report['comparisons'], report['forecasts'])
    print('CPU', process_time()-start)

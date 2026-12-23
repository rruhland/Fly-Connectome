"""CL715. Delay all updates until a valid sighting supplies their target."""
from hashlib import sha256
import json
import numpy as np
from .visible_settling import ROOT, CASES


class Learner:
    def __init__(self):
        self.a = np.eye(7)*2
        self.b = np.zeros(7)

    def update(self, x, target):
        self.a += np.outer(x, x)
        self.b += x*target

    def predict(self, x):
        return float(x @ np.linalg.solve(self.a, self.b))


def forecast(rows, case, memory, learn):
    # No truth or case flags inside the predictor. One public packet at a time.
    heights, recent, pending, guesses = [], [], {}, {}
    for row in rows:
        i = row['i']
        heights.append(row['height'])
        point = row['seen'][case]
        if point is None:
            recent.clear()
            continue
        value = point['corrected']
        if i in pending and learn:
            memory.update(pending[i], value)
        recent.append(value)
        if len(recent) < 3 or len(heights) < 5:
            continue
        x = np.r_[recent[-3:], np.diff(heights[-5:])]
        pending[i+2] = x
        guesses[i+2] = memory.predict(x)
    return guesses


def average(values):
    return float(np.mean(values)) if values else None


def metrics(samples, keys):
    return dict(n=len(samples), **{key: average([abs(r[key]) for r in samples]) for key in keys})


def group(trials, case):
    moving = case in ('flex', 'both')
    keys = ('zero', 'raw', 'persist', 'online', 'frozen', 'reset')
    shared, learned = Learner(), Learner()
    errors, sensed, offers = [], [], 0
    for k, trial in enumerate(trials):
        guesses = dict(online=forecast(trial, case, shared, True),
                       frozen=forecast(trial, case, learned, k<2),
                       reset=forecast(trial, case, Learner(), True))
        start = next(r['i'] for r in trial if r['hold'] is not None)
        for row in trial:
            if row['hold'] is None:
                continue
            offers += 1
            i = row['i']
            point = row['seen'][case]
            truth = row['truth'] if moving else 0.
            if point:
                diff = point['corrected']-truth
                sensed.append(dict(raw=point['raw']-truth, corrected=diff, over=abs(diff)>2.))
            if i not in guesses['online']:
                continue
            old = trial[i-2-trial[0]['i']]
            assert old['i'] == i-2
            oldpoint = old['seen'][case]
            errors.append(dict(zero=-truth, raw=oldpoint['raw']-truth, persist=oldpoint['corrected']-truth,
                               **{key: guesses[key][i]-truth for key in guesses},
                               trial=k, early=i<start+5, held=row['hold']>=3))
    sensor = metrics(sensed, ('raw','corrected','over'))
    sensor['coverage'] = len(sensed)/offers
    def subset(test):
        return metrics([r for r in errors if test(r)], keys)
    return dict(sensor=sensor, forecasts=len(errors), offers=offers,
                trials=[subset(lambda r: r['trial']==k) for k in range(4)],
                early=subset(lambda r: r['early']), held=subset(lambda r: r['held']),
                test=subset(lambda r: r['trial']>=2))


def review(groups):
    visible = all(s['sensor']['coverage']>=.90 for s in groups.values())
    shake = groups['shake']['sensor']
    measured = (visible and shake['corrected']<=.7*shake['raw'] and
                all(groups[k]['sensor']['over']<.05 for k in ('rigid','shake')))
    scores = {k: g['test'] for k, g in groups.items()}
    predicts = all(scores[k]['n'] and
                   scores[k]['online'] <= .9*min(scores[k]['zero'], scores[k]['persist'])
                   for k in ('flex','both'))
    rigid = all(scores[k]['n'] and scores[k]['online'] <= .25 for k in ('rigid','shake'))
    return dict(measure=measured, forecast=predicts, rigid=rigid, keep=bool(measured and predicts and rigid))


def main():
    paths = [ROOT/f'case-{k}.json' for k in range(4)]
    cases = [json.loads(p.read_text()) for p in paths]
    result = {}
    for mode in ('fast','moved'):
        trials = [d[mode] for d in cases]
        assert all([r['i'] for r in t] == list(range(-10,61)) for t in trials)
        groups = {k: group(trials, k) for k in CASES}
        result[mode] = dict(groups=groups, **review(groups))
        print(mode, review(groups))
        for k, g in groups.items():
            print(k, {key: round(v, 4) if v is not None else None for key, v in
                      {**{'sensor_'+key: v for key, v in g['sensor'].items()}, **g['test']}.items()})
    result['hashes'] = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

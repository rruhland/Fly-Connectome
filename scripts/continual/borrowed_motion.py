"""CL950. Hold actuator dynamics constant across two different sources of motion."""
from pathlib import Path
from time import process_time
import json
import subprocess

import numpy as np

from . import movement_difference as diff, phase_transfer as table, table_receipts
from .movement_difference import audit, base, level

ROOT = Path('artifacts/cl950_borrowed_motion')
SCRIPT = Path(__file__).with_suffix('.cjs')


def bounded(increments):
    previous = np.zeros(3)
    sent = []
    for x in increments:
        v = np.floor((previous+x)/table.TICK+.5)
        previous = np.clip(np.clip(v, -34, 34)*table.TICK, previous-8*table.TICK, previous+8*table.TICK)
        sent.append(previous)
    return np.array(sent)


def practice(points):
    rng = np.random.default_rng(950)
    for point in points:
        x = table_receipts.current(point).sum(2)
        start = np.flatnonzero(x.any(axis=1))[0]
        window = np.zeros((30, 3))
        active = x[start:start+30]
        window[:len(active)] = active*table.RATIO
        sent = bounded(window)
        yield sent.tolist()
        yield bounded(rng.permutation(np.diff(sent, axis=0, prepend=0.))).tolist()


def queries(files):
    jobs = []
    for g in range(4):
        a, b = (audit.load(diff.run.ROOT/f'{k}-{g}.json.gz', files)['rows'] for k in ('negative', 'positive'))
        for r, s in zip(a, b, strict=True):
            if diff.contrast(r, s) is None:
                continue
            for trial in (r, s):
                trace = trial['trace']
                i = next(i for i, t in enumerate(trace) if t.get('readout'))
                _, u = diff.public(trace[i-1:i+diff.LENGTH])
                jobs.append((u[1:]-u[0]).tolist())
    return jobs


def fit(data):
    history = []
    u = np.asarray(data['u'])
    base.remember(history, np.asarray(data['q']), np.vstack([u, u[-1]]))
    return history[0]


def models(prep, matched, other, scrambled, library):
    def prior(bank, name='pooled'):
        a, b, _ = level.prepared(prep, bank, name)
        return np.linalg.solve(a, b[:, :, None])[:, :, 0]
    return dict(zero=np.zeros((3, 8)), generic=base.INITIAL, local=prior([], 'local'),
                direct=np.asarray(matched), matched=prior([matched]), other=prior([other]),
                scrambled=prior([scrambled]), pooled=prior(library), recall=prior(library, 'recall'))


def evaluate(data, lever):
    # Prefixes are selected by the experiment. No body label enters the posterior.
    records = []
    for body, runs in enumerate(data):
        prep = [dict(measured=[0, *q], issued=[0, *u]) for q, u in
                zip(runs[0]['q'][:-1], runs[0]['u'], strict=True)]
        tests = runs[49:]
        assert len(tests) == 20
        for j in range(24):
            i = 1+2*j
            library = [fit(d[i]) for d in data[:4]]
            donor = body if body < 4 else body-4
            control = donor ^ 2
            weights = models(prep, library[donor], library[control], fit(data[donor][i+1]), library)
            pairs = []
            for a, b in zip(tests[::2], tests[1::2], strict=True):
                q, u = [np.subtract(a[k], b[k]) for k in ('q', 'u')]
                errors = diff.errors(weights, q, u, lever)
                pairs.append({k: [v['angle'], v['lift']] for k, v in errors.items()})
            records.append(dict(body=body, game=j, pairs=pairs))
    return records


def grade(records):
    names = list(records[0]['pairs'][0])
    def metrics(body):
        pairs = [p for r in records if r['body'] in body for p in r['pairs']]
        return {k: np.mean([p[k] for p in pairs], axis=0).tolist() for k in names}
    scores = {k: metrics([2*i, 2*i+1]) for i, k in enumerate(('curve', 'limited', 'delayed'))}
    checks = {}
    for k, score in scores.items():
        def beats(a, b):
            return score[a][1] <= .9*score[b][1]
        checks[k] = dict(body=beats('matched', 'local') and beats('matched', 'other'),
                         source=beats('matched', 'scrambled'),
                         selection=beats('recall', 'pooled') and beats('recall', 'local'))
    return dict(scores=scores, checks=checks, each=[metrics([i]) for i in range(6)])


def main():
    start = process_time()
    files = {Path(__file__), SCRIPT, ROOT/'PROTOCOL.md', Path(table.__file__), Path(table_receipts.__file__), Path(diff.__file__),
             Path(base.__file__), Path(level.__file__), Path('artifacts/cl696_desk_response/results.json')}
    files.update(SCRIPT.with_name(name+'.cjs') for name in ('execution_memory', 'lag_probe', 'desk_response'))
    games = audit.load(table.DONOR, files)['games']
    assert len(games) == 24 and all(g['complete'] for g in games)
    lever = audit.load(diff.ROOT/'results.json', files)['lever']
    prep = [[min(8, 2*(i+1))*table.TICK]*3 for i in range(30)]
    jobs = [prep, *practice(g['points'][0] for g in games), *queries(files)]
    data = json.loads(subprocess.check_output(['node', str(SCRIPT)], input=json.dumps(jobs).encode()))
    records = evaluate(data, lever)
    result = grade(records)
    base.sim.play.save(ROOT/'predictions.json.gz', dict(jobs=jobs, data=data, records=records, lever=lever))
    files.add(ROOT/'predictions.json.gz')
    result.update(cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    for k, s in result['scores'].items():
        print(k, {n: round(v[1], 2) for n, v in s.items()}, result['checks'][k])
    print(result['cpu'])


if __name__ == '__main__':
    main()

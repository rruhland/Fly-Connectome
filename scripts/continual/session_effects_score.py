"""CL894. Keep all counterfactual feedback in the evaluator."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import grip_sessions as job, session_effects as learn, flight_lessons_score as audit

ROOT = job.ROOT
RULES = ('update', 'greedy', 'reverse', 'frozen', 'cold', 'plain', 'plus', 'minus', 'informed')


def inputs(files):
    groups = {i: [[] for _ in range(3)] for i in range(3)}
    cpu = 0.
    for i, angle in enumerate(job.ANGLES):
        for slot in range(4):
            data = audit.load(ROOT/f'case-{i}-{slot}.json.gz', files)
            cpu += data['cpu']
            for r in data['rows']:
                assert r['angle'] == angle and r['leg'] == 0 and r['slot'] == slot
                assert (np.asarray(r['side']) != 0).tolist() == [x[0] for x in r['awards']]
                assert i == 0 or bool(r['panel']) == (i > 2)
                groups[r['panel']][(0, 1, 2, 1, 2)[i]].append(r)
    ids = set()
    for g in groups.values():
        for rows in g:
            rows.sort(key=lambda r:r['game'])
            assert [r['game'] for r in rows] == list(range(24))
            assert [(r['id'], r['key']) for r in rows] == [(r['id'], r['key']) for r in g[0]]
        ids.update(r['id'] for r in g[0])
    assert len(ids) == 72
    return groups, cpu


def schedule(groups):
    for panel in (1, 2):
        for a, b in ((1, 2), (2, 1)):
            yield [(k, groups[panel][k][j]) for j, k in enumerate(np.repeat([0, a, b, 0], 6))]


def play(stream, effects, rule):
    memory = learn.Cold() if rule == 'cold' else learn.Belief(effects, rule)
    fixed = dict(plain=0, plus=1, minus=2)
    records = []
    for k, r in stream:
        if rule in fixed:
            action = fixed[rule]
        elif rule == 'informed':
            action = int(np.argmin(effects[k, :, 0]))
        else:
            action = memory.choose()
        side = r['side'][action]
        records.append(dict(action=action, legal=bool(side), stable=all(r['awards'][action])))
        memory.observe(action, side)
    return records


def evaluate(groups, effects, rule):
    streams = [play(stream, effects, rule) for stream in schedule(groups)]
    def array(name):
        return np.array([[r[name] for r in rows] for rows in streams])
    y, z, a = (array(k) for k in ('legal', 'stable', 'action'))
    return dict(legal=int(y.sum()), stable=int(z.sum()), panels=y.reshape(2, -1).sum(1).tolist(),
                blocks=y.reshape(4, 4, 6).sum((0, 2)).tolist(), first=y[:, ::6].sum(0).tolist(),
                choices=np.bincount(a.ravel(), minlength=3).tolist(), streams=streams)


def compare(group):
    def mask(rule):
        return np.array([[r['legal'] for r in row] for row in group[rule]['streams']])
    y = mask('update')
    delta = {r:dict(saved=int((y & ~mask(r)).sum()), lost=int((~y & mask(r)).sum())) for r in group}
    passed = all(group['update'][k] > group[r][k] for k in ('legal', 'stable')
                 for r in ('frozen', 'plain', 'plus', 'minus', 'reverse'))
    return dict(passed=passed and all(np.subtract(group['update']['panels'], group['frozen']['panels']) > 0),
                difference=delta)


def report():
    start = process_time()
    files = {Path(__file__), Path(learn.__file__), Path(audit.__file__), Path(job.__file__)}
    groups, cpu = inputs(files)
    practice = [[r['side'] for r in g] for g in groups[0]]
    output = {}
    for name in ('binary', 'halves'):
        effects = learn.fit(practice, name == 'halves')
        print(name, 1-effects[:, :, 0])
        results = {rule:evaluate(groups, effects, rule) for rule in RULES}
        analysis = compare(results)
        for rule, summary in results.items():
            print(rule, *list(summary.values())[:-1], analysis['difference'][rule])
        output[name] = dict(effects=effects.tolist(), records=results, **analysis)
    output['cpu'] = cpu+process_time()-start
    output['pins'] = {str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}
    print(output['cpu'])
    (ROOT/'results.json').write_text(json.dumps(output, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()

"""CL931. Direct multi-exchange regression with observed interventions."""
from copy import deepcopy
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import pending_travel_score as previous
from .pending_travel_score import desk, COUNT, worker, digest, load

ROOT = Path('artifacts/cl931_release_dynamics')
H = 3


def feature(q, u, t, wrote=None):
    """Predict at encoder read t using only references issued through t-1."""
    def row(a, i):
        return a[i] if i >= 0 else np.zeros(3)
    x = np.column_stack([row(u, t-1)-q[t],
        *(row(q, t-i)-row(q, t-i-1) for i in range(4)),
        *(row(u, t-i-1)-row(u, t-i-2) for i in range(4))])
    x = np.column_stack((x, (x.sum(0)-x)*.5))
    if wrote is not None:
        x = np.column_stack((x, x*int(not wrote)))
    return x


def changes(u, t):
    return np.diff(u[t:t+H], axis=0, prepend=[u[t-1] if t else np.zeros(3)]).T


class Forecast:
    def __init__(self, receipt=False):
        self.receipt = receipt
        size = (36 if receipt else 18)+H
        self.gram = np.eye(size)*.25
        self.rhs = np.zeros(size)

    def design(self, q, u, t, writes):
        return feature(q, u, t, writes[t] if self.receipt else None)

    def predict(self, q, u, t, writes):
        w = np.linalg.solve(self.gram, self.rhs)
        return self.design(q, u, t, writes)@w[:-H]

    def update(self, q, u, t, writes):
        # Once the whole horizon is observed, account for every intervening
        # command. At inference a constant reference means zero increments.
        x = np.column_stack((self.design(q, u, t, writes), changes(u, t)))
        self.gram += x.T@x
        self.rhs += x.T@(q[t+H]-q[t])


def replay(q, u, writes, models):
    predictions = []
    for i in range(len(q)):
        if i >= H:
            for k, model in models.items():
                if k == 'fixed' or (k == 'held' and changes(u, i-H).any()):
                    continue
                model.update(q, u, i-H, writes)
        predictions.append({k: m.predict(q, u, i, writes) for k, m in models.items()})
    return predictions


def assess(rows):
    if not rows:
        return None
    groups = sorted(set(r['id'] for r in rows))
    d = previous.average([[r for r in rows if r['id'] == i] for i in groups])
    d['ids'] = groups
    return d


def collect(data, meta, prior):
    models = dict(carry=Forecast(), receipt=Forecast(True), held=Forecast())
    result = []
    for a in data:
        if a.index == 51:
            models.update(fixed=deepcopy(models['carry']), cold=Forecast())
        if a.index >= 51:
            models['reset'] = Forecast()
        log = [v for v in meta if int(v['id']) == a.index]
        writes = [bool(int(v['wrote'])) for v in log]
        assert len(writes) == len(a.q)
        q, u = a.q*COUNT, a.u*COUNT
        pred = replay(q, u, writes, models)
        if a.index < 51:
            continue
        old = {r['t']: r for r in prior[a.index] if r['kind'] == 'pending'}
        ticks = [i for i in range(len(q)-H) if not changes(u, i).any()]
        assert ticks == list(old)
        for i in ticks:
            row = old[i]
            assert row['observed'] == (q[i+H]-q[i]).tolist()
            p = {k: row['predictions'][k] for k in ('still', 'table', 'commands')}
            p.update({k: x.tolist() for k, x in pred[i].items()})
            result.append(dict(id=a.index, t=i, wrote=writes[i], first=i-1 not in old,
                lift=float(log[i]['cmd_lift_mm']), observed=row['observed'], predictions=p))
    return result


def grade(rows):
    panels = dict(all=rows, without56=[r for r in rows if r['id'] != 56],
        retained=[r for r in rows if not r['wrote']], rewritten=[r for r in rows if r['wrote']],
        retained_other=[r for r in rows if not r['wrote'] and r['id'] != 56],
        first=[r for r in rows if r['first']])
    stats = {k: assess(rs) for k, rs in panels.items()}
    s = stats['all']
    a = s['result']
    m = a['carry']['mae']
    passed = (m <= .90*min(a[k]['mae'] for k in ('still', 'commands'))
        and a['carry']['correct'] >= .70*s['resolved']
        and all(stats[k]['result']['carry']['mae'] <= stats[k]['result']['still']['mae']
                for k in ('retained', 'without56')))
    return dict(stats=stats, passed=passed, update=m < min(a[k]['mae'] for k in ('fixed', 'cold')))


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(previous.__file__), Path(desk.__file__),
             Path(desk.base.__file__)}
    old = load(previous.ROOT/'results.json.gz', files)
    data, sha = desk.read()
    raw = subprocess.check_output(['git', 'show', desk.base.PUBLIC])
    assert sha256(raw).hexdigest() == sha == old['sha']
    meta = list(csv.DictReader(raw.decode().splitlines()))
    rows = collect(data, meta, {g['id']: g['rows'] for g in old['real']})
    d = grade(rows)
    for k, s in d['stats'].items():
        print(k, s['n'], s['resolved'], [(name, round(v['mae'], 4), v['correct'])
                                        for name, v in s['result'].items()])
    worker._write(ROOT/'results.json', dict(**d, rows=rows, source=desk.base.PUBLIC, sha=sha,
        cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

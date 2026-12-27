"""CL1727. Contrast causal action selection and hindsight on archived native grades."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import strike_choice as policy

ROOT = Path('artifacts/cl1727_strike_choice')
PRIOR = Path('artifacts/cl921_stroke_risk/results.json')
EARLY = Path('artifacts/cl1609_split_pace/trials.json.gz')
TRIALS = Path('artifacts/cl1696_early_refit/trials.json.gz')
LOCKS = {
    ROOT/'PROTOCOL.md': 'ea98c87c9ddeb1c1c948c67e125b518eaf066f23f62ae38af53bce9f85d3a461',
    PRIOR: '26831411aba7ec564b4d61cff02a7dfc3a0f0845811953f303efadb67f2111cb',
    EARLY: 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f',
    TRIALS: '989639d755b9de299970b4ee3361b021b293b6c7d59f906ab6f33a1ebf957dbf',
}
KEYS = ('hit', 'legal', 'stable')


def movement(u, q):
    """Match CL1696 per-window units and preserve the five axes."""
    u, q = np.asarray(u), np.asarray(q)
    assert u.shape == q.shape and u.shape[1] == 5 and len(q) >= 4
    out = {}
    for prefix, x in [('command', u), ('encoder', np.diff(q, axis=0))]:
        turns = (x[1:]*x[:-1] < 0) & (abs(x[1:]) > .001) & (abs(x[:-1]) > .001)
        out[prefix+'_turns'] = turns.sum(axis=0).tolist()
        out[prefix+'_rapid'] = [int((np.diff(np.flatnonzero(t)) <= 3).sum()) for t in turns.T]
        v = x * (60 if prefix == 'encoder' else 1)
        out[prefix+'_variation'] = np.abs(np.diff(v, axis=0)).sum(axis=0).tolist()
        out[prefix+'_rms'] = float(np.sqrt((v**2).mean()))
        jerk = 3600*np.diff(v, n=2, axis=0)
        out[prefix+'_jerk_per_speed'] = float(np.sqrt((jerk**2).mean()/max(1.e-20, (v**2).mean())))
    return out


def verify(rows, old):
    assert len(rows) == len(old) == 228
    assert [r['panel'] for r in rows] == [914]*113 + [1102]*115
    assert len(set(r['id'] for r in rows)) == 48
    assert sum(bool(r['fits']) for r in rows) == 71
    for i, (r, before) in enumerate(zip(rows, old, strict=True)):
        assert all(r[k] == before[k] for k in ('id', 'panel', 'leg', 'lead'))
        assert r['leg'] == (rows[i-1]['leg']+1 if i and rows[i-1]['id'] == r['id'] else 1)
        assert r['prior'] == i+159
        assert bool(r['fits']) == (r['radius'] > policy.WARNING)
        for j, old_id in enumerate((0, 2, 6)):
            assert r['legal'][j] == before['wins'][0][old_id]
            assert r['stable'][j] == all(test[old_id] for test in before['wins'])
            assert r['hit'][j] == before['hit'][old_id]
        assert r['checked'] == [j for j in r['native'] if r['legal'][j]]
        for j, index in enumerate(r['checked']):
            assert len(r['checks']) == 2
            assert r['stable'][index] == all(test[j] for test in r['checks'])
        for hit, won, stable in zip(*(r[k] for k in KEYS), strict=True):
            assert not (stable and not won or won and not hit)
        if r['fits']:
            assert r['native'] == list(range(16))
            assert np.max(abs(np.array(r['rates']))) <= .8
            n = min(map(len, r['q']))
            assert n > r['lead']
            r['motion'] = {}
            for j in (1, 3):
                alt = 4+3*j
                assert r['fits'][j][0]['score'] == min(a['score'] for a in r['fits'][j])
                assert r['rates'][j][:r['lead']] == r['rates'][alt][:r['lead']]
                assert r['q'][j][:r['lead']+1] == r['q'][alt][:r['lead']+1]
                for k in (j, alt):
                    r['motion'][k] = movement(r['rates'][k][:n], r['q'][k][:n])
    assert [sum(r[k][0] for r in rows) for k in KEYS] == [200, 180, 166]


def branches(rows, preparation):
    for row in rows:
        alt = 4+3*preparation if row['fits'] else preparation
        indices = (preparation, alt)
        yield dict(id=row['id'], panel=row['panel'], leg=row['leg'], gap=row['radius'],
                   miss=not row['hit'][0], **{k: [row[k][i] for i in indices] for k in KEYS},
                   motion=[row['motion'][i] for i in indices] if row['fits'] else [])


def replay(rows, prior, mode, *, trace=True):
    learner = policy.Choice(prior, mode)
    history = []
    for row in rows:
        if mode == 'reset' and row['leg'] == 1:
            learner = policy.Choice(prior, mode)
        gap = row['gap']
        if not trace and gap <= policy.WARNING:
            fit, p, q = False, None, None
        else:
            fit, p, q = learner.decide(gap)
        history.append((fit, p, q))
        learner.observe(gap, fit, row['legal'][fit])
    return history


def summary(rows, decisions, compare=None):
    used = [int(d[0]) for d in decisions]
    ref = [int(d[0]) for d in compare] if compare else [0]*len(rows)
    out = dict(n=len(rows), refits=sum(used))
    for key in KEYS:
        pairs = [(r[key][i], r[key][j]) for r, i, j in zip(rows, used, ref, strict=True)]
        out[key] = dict(total=sum(x for x, _ in pairs),
                        gained=sum(x and not y for x, y in pairs),
                        lost=sum(y and not x for x, y in pairs),
                        miss_rescues=sum(r['miss'] and r[key][i] for r, i in zip(rows, used, strict=True)))
    motion = [r['motion'][i] for r, i in zip(rows, used, strict=True) if r['motion']]
    if motion:
        out['motion'] = {k: np.mean([m[k] for m in motion], axis=0).tolist() for k in motion[0]}
    return out


def threshold(rows, k):
    """Hindsight bound on increasing-gap rules. Never queried by the learner."""
    values = sorted({policy.WARNING, *(r['gap'] for r in rows if r['gap'] > policy.WARNING)})
    def key(g):
        return (sum(r[k][r['gap'] > g] for r in rows), -sum(r['gap'] > g for r in rows))
    gap = max(values, key=key)
    total, negative = key(gap)
    return dict(gap=gap, total=total, refits=-negative,
                arbitrary=sum(any(r[k]) for r in rows))


def deletion(rows, prior, decisions):
    all_deltas = []
    for launch in sorted(set(r['id'] for r in rows)):
        ids = [i for i, r in enumerate(rows) if r['id'] != launch]
        rest = [rows[i] for i in ids]
        new = replay(rest, prior, 'carry', trace=False)
        def delta(actor, ref):
            return sum(r['legal'][a[0]]-r['legal'][b[0]]
                       for r, a, b in zip(rest, actor, ref, strict=True))
        entry = dict(omitted=launch)
        for mode in ('ordinary', 'frozen'):
            original = [decisions['carry'][i] for i in ids]
            ref = [decisions[mode][i] for i in ids]
            entry[mode] = dict(retained=delta(original, ref), replay=delta(new, ref))
        all_deltas.append(entry)
    return all_deltas


def evaluate(rows, prior):
    decisions = {mode: replay(rows, prior, mode) for mode in policy.MODES}
    groups = {'all': range(len(rows)), '914': range(113), '1102': range(113, 228),
              'first': [i for i, r in enumerate(rows) if r['leg'] == 1]}
    panels = {}
    for label, idx in groups.items():
        subset = [rows[i] for i in idx]
        d = {k: [v[i] for i in idx] for k, v in decisions.items()}
        panels[label] = dict(roles={mode: summary(subset, history) for mode, history in d.items()},
                             versus_frozen=summary(subset, d['carry'], d['frozen']),
                             bounds={k: threshold(subset, k) for k in KEYS[1:]})
    gap = panels['914']['bounds']['legal']['gap']
    transfer = summary(rows[113:], [(r['gap'] > gap,) for r in rows[113:]])
    omitted = deletion(rows, prior, decisions)
    advance = (all(panels[p]['roles']['carry'][k]['total'] > panels[p]['roles'][mode][k]['total']
                   for k in KEYS[1:] for mode in ('ordinary', 'frozen') for p in ('914', '1102'))
               and panels['all']['roles']['carry']['stable']['lost'] == 0
               and all(min(item[m].values()) > 0 for item in omitted for m in ('ordinary', 'frozen')))
    return dict(panels=panels, threshold_transfer=transfer, deletion=omitted,
                advance=advance, decisions=decisions,
                rows=[{k: v for k, v in r.items() if k != 'motion'} for r in rows])


def main():
    out = ROOT/'results.json.gz'
    if out.exists():
        raise FileExistsError(out)
    for path, expected in LOCKS.items():
        assert sha256(path.read_bytes()).hexdigest() == expected
    previous = json.loads(PRIOR.read_bytes())['previous']
    prior = [(r['radius'], not r['fault']) for r in previous]
    assert len(prior) == 159
    with gzip.open(EARLY) as f:
        old = json.load(f)['rows']
    with gzip.open(TRIALS) as f:
        rows = json.load(f)['rows']
    verify(rows, old)
    result = {k: evaluate(list(branches(rows, j)), prior)
              for k, j in [('continual', 3), ('fixed', 1)]}
    for name, ordinary, refit in [('continual', (182, 168), (181, 168)),
                                  ('fixed', (183, 168), (180, 166))]:
        panel = result[name]['panels']['all']['roles']
        for mode, expected in [('ordinary', ordinary), ('refit', refit)]:
            assert tuple(panel[mode][k]['total'] for k in KEYS[1:]) == expected
    result['pins'] = {str(path): digest for path, digest in LOCKS.items()}
    for path in (Path(__file__), Path(policy.__file__)):
        result['pins'][str(path.relative_to(Path.cwd()))] = sha256(path.read_bytes()).hexdigest()
    result['cpu'] = process_time()
    with out.open('xb') as f:
        f.write(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    print(result['cpu'], process_time(), result['continual']['advance'])


if __name__ == '__main__':
    main()

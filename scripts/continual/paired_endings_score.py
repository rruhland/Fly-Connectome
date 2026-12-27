"""CL1731. Evaluate held launches from earlier complete pairs only."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import paired_endings as policy, strike_choice_score as score
from .paired_endings_native import ROOT, PLAN

PRACTICE = ROOT/'practice.json.gz'
RISK = score.ROOT/'results.json.gz'


def load(path):
    with gzip.open(path) as f:
        return json.load(f)


def evidence():
    practice = load(PRACTICE)
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in practice['pins'].items())
    assert sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest() == PLAN
    assert sha256(score.TRIALS.read_bytes()).hexdigest() == score.LOCKS[score.TRIALS]
    assert sha256(RISK.read_bytes()).hexdigest() == 'f00ab3b26e35253eaa476fac82cf9056fc073b38148f27c1d1c2f27708c888f7'
    tests = load(score.TRIALS)
    assert tests['budget'] == practice['budget']
    train = practice['rows']
    assert len(train) == 159 and len(tests['rows']) == 228
    ids = {r['id'] for r in train}
    assert len(ids) == 24 and not ids.intersection(r['id'] for r in tests['rows'])
    assert [r['game'] for r in train] == sorted(r['game'] for r in train)
    assert all((r['gap'] > policy.WARNING) == ('legal' in r) for r in train)
    prior = [(r['gap'], r['radius'], *r['legal']) for r in train if 'legal' in r]
    choices = load(RISK)['continual']
    for i, row in enumerate(tests['rows']):
        old = choices['rows'][i]
        assert all(row[k] == old[k] for k in ('id', 'leg', 'panel'))
        row['risk_choice'] = choices['decisions']['frozen'][i][0]
        if row['fits']:
            n = min(map(len, row['q']))
            row['motion'] = {}
            for j in (0, 1, 3):
                alt = 4+3*j
                assert row['rates'][j][:row['lead']] == row['rates'][alt][:row['lead']]
                assert row['q'][j][:row['lead']+1] == row['q'][alt][:row['lead']+1]
                for k in (j, alt):
                    row['motion'][k] = score.movement(row['rates'][k][:n], row['q'][k][:n])
    return prior, tests['rows']


def omission(rows, prior, all_decisions):
    results = []
    for uid in sorted(set(r['id'] for r in rows)):
        ids = [j for j, r in enumerate(rows) if r['id'] != uid]
        rest = [rows[j] for j in ids]
        fixed = [all_decisions['paired'][j] for j in ids]
        rerun = policy.replay(rest, prior, 'paired')
        def delta(history, mode):
            return sum(r['legal'][d[0]] - r['legal'][all_decisions[mode][j][0]]
                       for r, d, j in zip(rest, history, ids, strict=True))
        results.append(dict(id=uid, **{k: [delta(fixed, k), delta(rerun, k)] for k in ('ordinary', 'frozen')}))
    return results


def evaluate(archive, prior, j):
    rows = list(score.branches(archive, j))
    for r, raw in zip(rows, archive, strict=True):
        r['radius'] = raw['fits'][j][0]['radius'] if raw['fits'] else None
        r['risk_choice'] = raw['risk_choice']
    decisions = {mode: policy.replay(rows, prior, mode) for mode in policy.MODES}
    panels = {'all': range(len(rows)), 'first': [i for i, r in enumerate(rows) if r['leg'] == 1]}
    for panel in (914, 1102):
        ids = [i for i, r in enumerate(rows) if r['panel'] == panel]
        games = list(dict.fromkeys(rows[i]['id'] for i in ids))
        assert len(games) == 24
        panels[str(panel)] = ids
        panels[str(panel)+'_first5'] = [i for i in ids if rows[i]['id'] in games[:5]]
    stats = {}
    for name, ids in panels.items():
        group = [rows[i] for i in ids]
        stats[name] = {}
        local = {k: [d[i] for i in ids] for k, d in decisions.items()}
        for mode, ds in local.items():
            summary = score.summary(group, ds)
            distances = [d[2] for d in ds if d[2] is not None]
            summary['support'] = [sum(d <= radius for d in distances) for radius in (1, 2)]
            summary['remote_choices'] = sum(d[0] and d[2] is not None and d[2] > 2 for d in ds)
            stats[name][mode] = summary
        stats[name]['paired_vs_frozen'] = score.summary(group, local['paired'], local['frozen'])
    omissions = omission(rows, prior, decisions)
    advance = (all(stats[p]['paired'][k]['total'] > stats[p][m][k]['total']
                   for p in ('914', '1102') for k in ('legal', 'stable') for m in ('ordinary', 'frozen'))
               and not stats['all']['paired']['stable']['lost']
               and all(min(d[k]) > 0 for k in ('ordinary', 'frozen') for d in omissions))
    for r in rows:
        del r['motion']
    return dict(rows=rows, decisions=decisions, stats=stats, omissions=omissions, advance=advance)


def main():
    prior, archive = evidence()
    result = {name: evaluate(archive, prior, j) for j, name in [(3, 'continual'), (0, 'wait'), (1, 'fixed')]}
    pairs = Counter(str(int(a))+str(int(b)) for _, _, a, b in prior)
    assert result['continual']['stats']['all']['prior_risk']['legal']['total'] == 184
    files = (PRACTICE, score.TRIALS, RISK, ROOT/'PROTOCOL.md', Path(policy.__file__),
             Path(__file__), Path(score.__file__))
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    result.update(cpu=process_time(), practice=pairs)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    print(pairs, process_time(), result['continual']['advance'])


if __name__ == '__main__':
    main()

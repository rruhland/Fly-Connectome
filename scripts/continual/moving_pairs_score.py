"""CL1732. Separate paired teaching from adaptation using just one's own receipt."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import paired_endings as paired, moving_pairs as model, strike_choice_score as score
from .moving_pairs_capture import ROOT

NATIVE = ROOT/'pairs.json.gz'
RISK = score.ROOT/'results.json.gz'
RECEIPTS = ('online', 'fixed', 'restart', 'erase', 'wrong')


def load(path):
    with gzip.open(path) as f:
        return json.load(f)


def replay(rows, prior, mode):
    if mode not in RECEIPTS:
        return paired.replay(rows, prior, mode)
    player = model.Receipt(prior, mode)
    history = []
    for r in rows:
        if r['leg'] == 1 and mode == 'restart':
            player.reset()
        d = player.decide(r['gap'], r['radius'])
        use = d[0]
        history.append(d)
        player.observe(use, r['radius'] if use else r['gap'], r['legal'][use])
    return history


def evidence(archive, risk, practice, tests, teacher):
    i = 2 if teacher else 1
    key = 'teacher_gap' if teacher else 'radius'
    prior = [(r['gap'], r[key], r['legal'][0], r['legal'][i]) for r in practice]
    rows = []
    it = iter(tests)
    for raw, choice in zip(archive, risk, strict=True):
        r = dict(id=raw['id'], panel=raw['panel'], leg=raw['leg'], gap=raw['radius'],
                 radius=None, risk_choice=choice[0], miss=not raw['hit'][0], motion=[])
        r.update({k: [raw[k][3]]*2 for k in score.KEYS})
        if raw['fits']:
            new = next(it)
            assert all(new[k] == raw[k] for k in ('panel', 'id', 'leg', 'lead'))
            assert new['gap'] == r['gap']
            r['radius'] = new[key]
            if teacher:
                for k in score.KEYS:
                    r[k][1] = raw[k][13]
            else:
                for k in ('legal', 'hit'):
                    r[k][1] = new[k][1]
                assert len(new['shifted']) == 2*new['legal'][1]
                r['stable'][1] = new['legal'][1] and all(new['shifted'])
            n = min(*map(len, new['q']), *map(len, raw['q']))
            for data, j in ((raw, 3), (raw, 13) if teacher else (new, 1)):
                r['motion'].append(score.movement(data['rates'][j][:n], data['q'][j][:n]))
        rows.append(r)
    assert next(it, None) is None
    return prior, rows


def omissions(rows, prior, decisions, mode, frozen):
    results = []
    for uid in sorted({r['id'] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r['id'] != uid]
        subset = [rows[i] for i in ids]
        same = [decisions[mode][i] for i in ids]
        updated = replay(subset, prior, mode)
        def delta(d, other):
            return sum(r['legal'][z[0]]-r['legal'][decisions[other][i][0]]
                       for r, z, i in zip(subset, d, ids, strict=True))
        results.append(dict(id=uid, **{k: [delta(same, k), delta(updated, k)] for k in ('ordinary', frozen)}))
    return results


def evaluate(prior, rows):
    decisions = {mode: replay(rows, prior, mode) for mode in (*paired.MODES, *RECEIPTS)}
    groups = {'all': range(len(rows)), '914': range(113), '1102': range(113, 228),
              'first': [i for i, r in enumerate(rows) if r['leg'] == 1]}
    stats = {k: {mode: score.summary([rows[i] for i in idx], [ds[i] for i in idx])
                 for mode, ds in decisions.items()} for k, idx in groups.items()}
    omitted = {}
    advance = {}
    for mode, frozen in (('paired', 'frozen'), ('online', 'fixed')):
        omitted[mode] = omissions(rows, prior, decisions, mode, frozen)
        def rapid(k):
            return sum(stats['all'][k]['motion']['encoder_rapid'])
        advance[mode] = (all(stats[p][mode][k]['total'] > stats[p][ref][k]['total']
                             for p in ('914', '1102') for k in ('legal', 'stable')
                             for ref in ('ordinary', frozen))
                         and not stats['all'][mode]['stable']['lost']
                         and all(min(r[ref]) > 0 for r in omitted[mode] for ref in ('ordinary', frozen))
                         and rapid(mode) <= rapid('ordinary'))
    for r in rows:
        del r['motion']
    pairs = Counter(str(int(a))+str(int(b)) for _, _, a, b in prior)
    return dict(advance=advance, stats=stats, decisions=decisions, rows=rows,
                omissions=omitted, practice=pairs, prior=prior)


def main():
    data = load(NATIVE)
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in data['pins'].items())
    archive = load(score.TRIALS)['rows']
    risk = load(RISK)['continual']['decisions']['frozen']
    practice = [r for r in data['rows'] if r['panel'] == 909]
    tests = data['rows'][len(practice):]
    assert len(tests) == 71 and len(archive) == 228
    assert not {r['id'] for r in practice}.intersection(r['id'] for r in archive)
    result = {k: evaluate(*evidence(archive, risk, practice, tests, teacher))
              for k, teacher in (('direct', False), ('teacher', True))}
    result['ms'] = np.percentile([r['ms'] for r in tests], [50, 99, 100]).tolist()
    files = (NATIVE, RISK, score.TRIALS, Path(__file__), Path(paired.__file__), Path(score.__file__))
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    result['cpu'] = process_time()
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    print(process_time())


if __name__ == '__main__':
    main()

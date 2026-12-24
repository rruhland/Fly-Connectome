"""CL879. Score public-history predictions on existing verified native branches."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import flight_lessons as learn, motion_attention

ROOT = learn.ROOT
INPUTS = ['cl486_live_revision/online', 'cl488_fresh_revision/online', 'cl523_rolling_mode/rolling']


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def load(path, files):
    files.add(path)
    data = path.read_bytes()
    d = json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)
    assert all(digest(k) == v for k, v in d['pins'].items())
    return d


def extract(i, cases, files):
    root = ROOT.parent/INPUTS[i]
    games = load(root/'live-0.json.gz', files)['games']
    proofs = load(root/'replay-0.json', files)['proofs']
    assert len(games) == len(proofs) == 24
    cases = sorted(cases, key=lambda r: (r['game'], r['leg']))
    rows = []
    for j, (g, proof) in enumerate(zip(games, proofs, strict=True)):
        assert g['complete'] and len(g['requests']) == 1+g['returns']
        p = g['points'][-1]
        assert p['reason'] == 'arm_fault' and proof[-1]['count']['closing'] == g['returns']
        offset = sum(len(point['obs']) for point in g['points'][:-1])
        for leg, request in enumerate(g['requests']):
            case = cases[len(rows)]
            key = request['choice']['f']+[request['choice']['key']]
            assert (j, leg, p['card']['id'], key) == tuple(case[k] for k in ('game','leg','id','key'))
            obs = p['obs'][request['tick']-offset:]
            stop = next((t for t in range(1, len(obs)) if obs[t][0]), len(obs))
            frames = [x for _, x, *_ in obs[:stop]]
            won = stop < len(obs)
            legal = [r[0] for r in case['awards']]
            assert won == legal[0] == (leg < g['returns'])
            rows.append(dict(game=j, id=case['id'], leg=leg, key=key, legal=legal,
                             stable=[all(r) for r in case['awards']], length=stop,
                             full=learn.classify(won, frames), early=learn.classify(won, frames[:50]),
                             reason='won' if won else p['terminal']['reason']))
    assert len(rows) == len(cases)
    return rows


def counts(rows):
    result = {}
    for field in ('full', 'early'):
        kinds = {}
        for k in learn.TYPES:
            group = [r for r in rows if r[field] == k]
            kinds[k] = dict(n=len(group), reasons=dict(Counter(r['reason'] for r in group)),
                            possible=sum(any(r['legal'][1:]) for r in group),
                            stable=sum(any(r['stable'][1:]) for r in group))
        result[field] = kinds
    return result


def evaluate(rows, trace):
    idx = [s['choice'] for s in trace]
    y, stable = [np.asarray([r[k] for r in rows]) for k in ('legal', 'stable')]
    choice = (np.arange(len(rows)), idx)
    won = y[choice]
    saved = won & ~y[:, 0]
    lost = ~won & y[:, 0]
    return dict(legal=int(won.sum()), stable=int(stable[choice].sum()), changed=sum(i != 0 for i in idx),
                saves=int(saved.sum()), losses=int(lost.sum()),
                scores=np.bincount([r['game'] for r in rows], weights=won, minlength=24).astype(int).tolist(),
                trace=trace)


def decision(records):
    main = records['full']
    differences = {}
    for k, runs in records.items():
        changes = np.array([np.subtract(a['scores'], b['scores']) for a, b in zip(main, runs, strict=True)])
        differences[k] = dict(delta=int(changes.sum()), without_best=int(changes.sum()-changes.max(initial=0)),
                              panels=changes.sum(axis=1).tolist(),
                              stable=sum(a['stable']-b['stable'] for a, b in zip(main, runs, strict=True)))
    ref = differences['original']
    passed = (ref['delta'] >= 3 and min(ref['panels']) > 0 and ref['without_best'] > 0 and ref['stable'] >= 0
              and all(differences[k]['delta'] > 0 for k in ('binary', 'early', 'reverse', 'frozen')))
    return dict(passed=passed, differences=differences)


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), Path(learn.__file__), Path(motion_attention.__file__)}
    a = load(ROOT.parent/'cl658_effect_modes/results.json', files)['rows']
    b = load(ROOT.parent/'cl659_mode_feedback/results.json', files)['panels']
    rows = [extract(i, panel, files) for i, panel in enumerate([a]+b)]
    assert len({r['id'] for panel in rows for r in panel}) == 72
    assert list(map(len, rows)) == [93, 122, 66]
    training, *panels = rows
    results = {}
    for mode in learn.MODES:
        results[mode] = [evaluate(panel, learn.stream(mode, training, panel)) for panel in panels]
        print(mode, [(r['legal'], r['stable'], r['changed'], r['saves'], r['losses']) for r in results[mode]])
    output = dict(rows=rows, counts=[counts(p) for p in rows], records=results, **decision(results),
                  pins={str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files})
    output['cpu'] = process_time()-start
    print(output['passed'], output['cpu'])
    (ROOT/'results.json').write_text(json.dumps(output, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()

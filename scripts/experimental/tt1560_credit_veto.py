"""Retrospective direct choice from public onset packets and prior legal awards."""
from pathlib import Path
import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt1155_practice_archive import finger
from .tt1453_motion_prior import fold, side

ROOT = Path('artifacts/tt1560_credit_veto')
A = Path('artifacts')
TRAIN = A/'tt1473_unified_wings/protocol.json'
CENTER = A/'tt1453_motion_prior/protocol.json'
PATHS = A/'tt1500_cross_arrivals'
LAWS = A/'tt1515_wrist_servo'
PANELS = {'tt1508': A/'tt1508_all_replies', 'tt1504': A/'tt1504_coverage'}


def feature(tick, center):
    x = tick['x']
    eta = (-1.53-x[1])/x[4]
    s = side(x)
    q = fold(tick['q'], s, center)
    return np.r_[abs(x[0]+eta*x[3]), eta, x[2], s*x[3], x[4:6], q,
                 fold(tick['ref'], s, center)-q]


def neighbors(query, x, group):
    distance = np.linalg.norm((x-query)/np.maximum(x.std(0), 1.e-9), axis=1)
    order = np.argsort(distance, kind='stable')
    first = np.unique(group[order], return_index=True)[1]
    return order[np.sort(first)]


def vote(awards, k=4, veto=True, majority=True):
    """Index 0 means retain the incumbent. Ties favor the first action."""
    count = awards[:k].sum(0)
    assert len(awards) >= k
    if (veto and count[0]) or (majority and 2*count.max() <= k):
        return 0
    return int(count.argmax())


def decide(x, y, groups, origin, queries, exclude):
    choices = {f'k{k}': [] for k in range(1, 9)}
    choices.update({name: [] for name in ('camera', 'no_error', 'no_veto', 'plurality',
                                         'cross_only', 'cross_plurality')})
    audit = []
    for obs, held in zip(queries, exclude, strict=True):
        keep = np.flatnonzero(~held)
        allowed = ~held[origin]

        def local(width):
            near = keep[neighbors(obs[:width], x[keep, :width], groups[keep])[:8]]
            votes = y[near].copy()
            votes[:, 1:1+len(origin)] &= allowed
            return near, votes

        near, votes = local(x.shape[1])
        for k in range(1, 9):
            choices[f'k{k}'].append(vote(votes, k))
        for name, width in [('camera', 6), ('no_error', 11)]:
            choices[name].append(vote(local(width)[1]))
        choices['no_veto'].append(vote(votes, veto=False))
        choices['plurality'].append(vote(votes, majority=False))
        support = votes[:4].sum(0)
        audit.append(dict(near=near[:4].tolist(), prior=int(support[0]),
                          majority=(np.flatnonzero(support[1:] >= 3)+1).tolist(),
                          peak=int(support[1:].max())))
        votes[:, 1:1+len(origin)] &= groups[near, None] != groups[origin]
        choices['cross_only'].append(vote(votes))
        choices['cross_plurality'].append(vote(votes, majority=False))
    return choices, audit


def evaluate(choices, audit, outcomes, origin, exclude):
    prior = outcomes[:, 0]
    stats = {}
    for name, picks in choices.items():
        actual = outcomes[np.arange(len(prior)), picks]
        stats[name] = dict(legal=int(actual.sum()), saved=int((actual & ~prior).sum()),
                           lost=int((~actual & prior).sum()), changed=int(np.count_nonzero(picks)))
    missed = dict(uncovered=[], vetoed=[], weak=[], misranked=[], recovered=[])
    for i in np.flatnonzero(~prior).tolist():
        legal = outcomes[i, 1:].copy()
        legal[:len(origin)] &= ~exclude[i, origin]
        if not legal.any():
            reason = 'uncovered'
        elif audit[i]['prior']:
            reason = 'vetoed'
        elif audit[i]['peak'] < 3:
            reason = 'weak'
        elif not outcomes[i, choices['k4'][i]]:
            reason = 'misranked'
        else:
            reason = 'recovered'
        missed[reason].append(i)
    return dict(n=len(prior), prior=int(prior.sum()), stats=stats, missed=missed,
                picks=choices['k4'], audit=audit)


def report():
    files = {Path(__file__).resolve().relative_to(Path.cwd()), TRAIN, CENTER}
    files.update(Path("scripts/experimental")/f for f in
                 ("tt1453_motion_prior.py", "tt1155_practice_archive.py", "tt4_transfer_trial.py"))
    center = _read(CENTER)['center']

    def stored(folder):
        summary, protocol = folder/'summary.json', folder/'protocol.json'
        files.update((summary, protocol))
        data = _read(summary)
        assert data['protocol'] == _hash(protocol)
        return data

    def observations(rows):
        features, releases = [], []
        for r in rows:
            f = Path(r['f'])
            files.add(f)
            pt = _read(f)['points'][r['j']]
            features.append(feature(pt['windows'][r['k']]['ticks'][0], center))
            releases.append(finger(pt['shot']))
        return np.array(features), np.array(releases)

    rows = _read(TRAIN)['rows']
    x, releases = observations(rows)
    groups = np.array([r['launch'] for r in rows])
    paths = stored(PATHS)['legal']
    origin = np.array([d['source'] for d in _read(PATHS/'protocol.json')['demos']])
    laws = stored(LAWS)['rows']
    assert np.array_equal(groups[:, None] == groups, releases[:, None] == releases)
    for r, law, release in zip(rows, laws, releases, strict=True):
        assert (r['prefix'], r['paid'], release) == (law['prefix'], law['prior_legal'], law['release'])
    y = np.array([[r['paid']]+p+l['legal'][0]+l['legal'][1]
                  for r, p, l in zip(rows, paths, laws, strict=True)], dtype=bool)
    assert y.shape == (72, 141) and len(origin) == 76
    exclude = groups[:, None] == groups
    out = dict(source=evaluate(*decide(x, y, groups, origin, x, exclude), y, origin, exclude))
    for name, folder in PANELS.items():
        test = stored(folder)['rows']
        queries, measured = observations(test)
        assert not set(measured).intersection(releases)
        assert not set(r['launch'] for r in test).intersection(groups)
        exclude = np.zeros((len(test), len(x)), bool)
        decisions = decide(x, y, groups, origin, queries, exclude)
        actual = np.array([[r['paid']]+r['sequence']+r['laws'][0]+r['laws'][1] for r in test])
        out[name] = evaluate(*decisions, actual, origin, exclude)
    out['pins'] = {str(f): _hash(f) for f in sorted(files)}
    return out


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', report())

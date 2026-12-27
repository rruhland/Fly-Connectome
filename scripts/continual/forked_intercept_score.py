"""CL1912. Recheck receipt, public branching, motion and transfer independently."""
from pathlib import Path
import json

import numpy as np

from . import forked_intercept_stress as stress, forked_intercept_transfer as transfer
from .forked_intercept_stress import ROOT, game, test, read, digest, pins, cpu
from .rally_reuse_score import motion

REPORT = ROOT/'results.json'
ROLES = ('informed', 'fixed0', 'fixed1', 'shared', 'wrong', 'late', 'option0_0.75')


def tally(trial):
    return [sum(v['win'] for v in trial['grades']),
            sum(v['win'] and v['radius'] is not None and v['radius'] <= .05 for v in trial['grades'])]


def performance(row, k):
    return {name: row['tests'][k][row['index'][name]['ids'][k]] for name in ROLES}


def metrics(paired):
    points = {k: [] for k in ROLES}
    for r in paired['rows']:
        for alt in range(2):
            trials = performance(r, alt)
            paths = {k: t['history'][:-1]+t['q'] for k, t in trials.items()}
            n = min([len(x) for x in paths.values()]+[len(t['tape']) for t in trials.values()])
            for name, t in trials.items():
                points[name].append(dict(actions=t['tape'][:n-1], obs=[[0, None, q] for q in paths[name][:n]]))
    return {k: motion([dict(points=p)]) for k, p in points.items()}


def events(r):
    contact, = [e for e in r['events'] if e['kind'] == 'contact' and e['side'] == -1]
    legal, = [e for e in r['events'] if e['kind'] == 'legal_return' and e['side'] == -1]
    return contact, legal


def check(bank, limits, r):
    agent, ix, distance = bank.recall(r['obs'][0][3], r['obs'][0][1], limits)
    assert (ix, distance) == (r['selected'], r['dist'])
    for obs, u in zip(r['obs'], r['actions'], strict=True):
        pred = agent.command(obs[1], obs[3]) if agent.k < agent.rates.shape[1] else np.zeros(5)
        np.testing.assert_array_equal(pred, u)
    assert agent.read == r['read'] and agent.branch == r['branch']
    credit = [v for v in r['events'] if v['kind'] == 'legal_return' and v['side'] == 1]
    assert len(credit) == 1+int(r['award'])
    return credit[0]


def summarize(paired, active, dense, changed, items):
    bank = game.lessons(paired, items)
    limits = np.array(paired['limits'])
    names = ['informed', 'fixed0', 'fixed1', 'shared', 'wrong', 'late', 'option0_0.75']
    receipts = []
    assert len(active['rows']) == len(dense['rows']) == len(changed['rows']) == 6
    for k, (r, d, z) in enumerate(zip(active['rows'], dense['rows'], changed['rows'], strict=True)):
        offer, branch = divmod(k, 2)
        src = items[offer][1][branch]
        assert r['i'] == z['i'] == d['i'] == src['i'] and branch == r['alternate'] == z['alternate']
        assert check(bank, limits, r) == check(bank, limits, z)
        # Native events contain tuples. Compare the JSON round trips on both sides.
        assert events(r) == events(src)
        assert r['award'] == d['continuous']['grades'][10]['win']
        old, new = z['requests'][0]
        assert old[1:] == new[1:] and abs(abs(new[0]-old[0])-.02) < 1.e-10
        before = np.array(events(r)[1]['ball'][:2])
        after = np.array(events(z)[1]['ball'][:2])
        distance = np.linalg.norm(after-before)*1000.
        primary = performance(paired['rows'][offer], branch)
        record = dict(i=r['i'], alt=branch, original_target=old[0], bounce=before.tolist(),
                      changed_bounce=after.tolist(), displacement=float(distance), read=r['read'],
                      nominal=[bool(primary[name]['grades'][0]['win']) for name in names],
                      active=r['award'], changed=z['award'], flip=r['branch'] != z['branch'],
                      checks={name: tally(d[name]) for name in ('continuous', 'rounded', 'late', 'wrong', 'nearest')},
                      omitted=None if d['omit']['abstained'] else tally(d['omit'])[0])
        receipts.append(record)
    prefixes = []
    for a, b in zip(active['rows'][::2], active['rows'][1::2]):
        seen = next(i for i, (u, v) in enumerate(zip(a['obs'], b['obs'])) if u != v)
        acted = next(i for i, (u, v) in enumerate(zip(a['actions'], b['actions'])) if u != v)
        assert seen <= acted == min(a['read'], b['read'])
        prefixes.append(dict(i=a['i'], start=a['start'], observed=seen, moved=acted))
    other = dense['other']
    assert len(other) == 28 and sum(r['base'] for r in other) == 22
    offers = [dict(i=r['i'], j=r['j'], distance=r['info']['dist'], prior=r['base'],
                   award=bool(tally(r['trial'])[0])) for r in other if 'trial' in r]
    return dict(receipts=receipts, prefixes=prefixes, motion=metrics(paired), other=offers,
                roles=names, nominal=np.sum([r['nominal'] for r in receipts], axis=0).tolist(),
                reissued=sum(len(r['actions']) for group in (active, changed) for r in group['rows']))


def main():
    paths = (test.OUT, game.OUT, stress.OUT, transfer.OUT)
    data = list(map(read, paths))
    for record in data:
        assert all(digest(k) == h for k, h in record['pins'].items())
    files = {*paths, Path(__file__), Path('scripts/continual/rally_reuse_score.py')}
    result = summarize(*data, list(test.cases(files)))
    result.update(pins=pins(files), scoring=cpu(), cpu=[v['cpu'] for v in data])
    with REPORT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(result['nominal'], result['reissued'])
    print([r['changed'] for r in result['receipts']])
    print([r['displacement'] for r in result['receipts']])


if __name__ == '__main__':
    main()

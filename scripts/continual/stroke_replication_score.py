"""CL914. Audit cross-game learning, prior transfer and matched native counts."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import stroke_replication_replay as proof, intercept_games_score as old
from .stroke_replication_replay import run, ROOT, DECK, ROLES, train, digest
from .fresh_revision import _read, _write


def audit(games, role, prior, n):
    # Refit the scalar in batch at every decision from earlier measurements.
    a, b = (prior.cross, prior.norm) if role in ('fixed', 'continue') else (0., 1.)
    offset = n if role in ('fixed', 'continue') else 0
    trace, x, y = [], [], []
    for i, g in enumerate(games):
        if role == 'reset':
            x.clear()
            y.clear()
        obs = [o for p in g['points'] for o in p['obs']]
        for j, r in enumerate(g['requests']):
            z = r['revision']
            gain = np.clip((a+sum(x))/(b+sum(y)), 0., 1.5)
            np.testing.assert_allclose(z['gain'], gain, atol=1.e-12, rtol=0.)
            assert r['history'] == offset+len(x)
            t = r['tick']
            delta, weight = run.revise.change(obs[t][1], obs[t+run.revise.K][1])
            np.testing.assert_array_equal(delta, z['delta'])
            assert weight == z['weight']
            if z['changed']:
                assert z['length'] <= 4
            trace.append(dict(game=i, leg=j, gain=z['gain'], changed=z['changed'], won=j<g['returns']))
            if 'later' in z:
                k = z['learned_at']
                at, f = run.revise.cam.measurement([o[1] for o in obs[t:t+k+1]])
                assert at == k and k >= run.revise.K
                np.testing.assert_array_equal(f, z['later'])
                if role != 'fixed':
                    d = (weight*delta[:3])/run.revise.SCALE
                    x.append(float(d@((f[:3]-r['choice']['f'][:3])/run.revise.SCALE)))
                    y.append(float(d@d))
        assert g['history'] == offset+len(x)
    return trace


def effects(stats, games):
    result = {}
    for a, b in (('carry', 'reset'), ('continue', 'fixed'), ('continue', 'carry'), ('carry', 'fixed')):
        s, t = stats[a], stats[b]
        delta = np.subtract(s['scores'], t['scores'])
        trimmed = int(delta.sum() - max(0, delta.max()))
        result[f'{a}-{b}'] = dict(net=int(delta.sum()), without_best=trimmed,
            longer=int((delta>0).sum()), shorter=int((delta<0).sum()), delta=delta.tolist(),
            first=[old.review.checks.earlier.first(g, h) for g, h in zip(games[a], games[b], strict=True)],
            saved=[i for i, (x, y) in enumerate(zip(s['scores'], t['scores'], strict=True)) if x and not y],
            lost=[i for i, (x, y) in enumerate(zip(s['scores'], t['scores'], strict=True)) if y and not x],
            passed=trimmed>0 and s['median']>=t['median'] and s['zeros']<=t['zeros'])
    return result


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w
    start = process_time()
    files = {Path(__file__), ROOT/'sources.json.gz'}
    files.update(Path(m.__file__) for m in (proof, proof.prior, run, old, old.wrist, old.wrist.old,
        old.review, old.review.checks, old.review.checks.earlier, old.review.checks.audit,
        old.review.checks.audit.audit, old.review.checks.audit.timing, w))
    assert all(digest(k) == v for k, v in _read(ROOT/'sources.json.gz').items())
    deck = train.load(DECK, files)['deck']
    prior, n = run.fit(train.load(run.PRACTICE, files)['games'])
    cpu = 0.
    games, stats, updates = {}, {}, {}
    for i, role in enumerate(ROLES):
        data = train.load(proof.play(i), files)
        assert data['role'] == role
        cpu += data['cpu']
        gs = games[role] = data['games']
        assert [g['points'][0]['card'] for g in gs] == deck['assessment']
        assert len(gs) == 24
        updates[role] = audit(gs, role, prior, n)
        s = stats[role] = old.review.summary(gs)
        s['motion'] = old.motion(gs)
        print(role, s['scores'], s['total'], s['median'], s['zeros'], s['halves'])
    seen = set()
    steps, unique = 0, 0
    for k, expected in enumerate(proof.groups(list(games.values()))):
        d = train.load(ROOT/f'proof-{k}.json', files)
        assert d['role'] == ROLES[k]
        cpu += d['cpu']
        for r, pair in zip(d['rows'], expected, strict=True):
            i, refs = pair
            assert (r['i'], r['roles']) == pair
            unique += 1
            steps += sum(p['steps'] for p in r['proof'])
            for j in refs:
                assert (i, j) not in seen
                seen.add((i, j))
                g = games[ROLES[j]][i]
                assert proof.prior.same_physics(g, games[ROLES[refs[0]]][i])
                assert g['complete'] and g['points'][-1]['reason'] == 'arm_fault'
                assert g['returns'] == len(g['requests'])-1 == r['proof'][-1]['count']['closing']
                for p, check in zip(g['points'], r['proof'], strict=True):
                    assert check['events'] == w.digest_json(p['events'])
                    assert check['placements'] == w.digest_json(p['placements'])
                    assert check['count']['closing'] == p['closing_count']
    assert len(seen) == 96
    comparisons = effects(stats, games)
    print([(k, v['net'], v['without_best'], v['passed']) for k, v in comparisons.items()])
    _write(ROOT/'results.json', dict(stats=stats, comparisons=comparisons, updates=updates, unique=unique,
        prior=dict(n=n, gain=prior.read()), steps=steps, cpu=cpu+process_time()-start,
        replicated=stats['carry']['median']>=5 and stats['carry']['zeros']<=1,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    report()

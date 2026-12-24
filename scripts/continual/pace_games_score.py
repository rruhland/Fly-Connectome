"""CL930. Verify optical and early pace updates and unique replay receipts."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import pace_games_replay as proof, stroke_replication_score as earlier
from .pace_games_replay import run, ROOT, ROLES, DECK, witness
from .pace_games import train, digest, motor, pace
from .stroke_replication_score import old, _read, _write


def audit(games, role, prior, bank):
    history = list(prior) if role in ('carry', 'fixed') else []
    rows = []
    for i, game in enumerate(games):
        obs = [r for p in game['points'] for r in p['obs']]
        for j, r in enumerate(game['requests']):
            prep = r['revision'].get('pace')
            if prep is None:
                continue
            assert j > 0 and role != 'original'
            t = r['tick']
            s = t-prep['lead']
            assert game['requests'][j-1]['tick'] < s < t
            assert any(o[0] for o in obs[game['requests'][j-1]['tick']+1:s+1])
            assert obs[s][1][4] < -.85
            key = np.array(obs[s][1])/pace.vision.SCALE
            assert prep['n'] == len(history)
            pred = pace.vision.predict(history, key)
            np.testing.assert_array_equal(pred, prep['rate'])
            idx, w = motor.address(bank[0], np.array(r['choice']['f']))
            code = w@bank[1][idx]
            speed = (code[:5]-4.*code[5:10])/max(1., r['clock']+code[10]+(t-s)-6.)
            rows.append(dict(game=i, leg=j, n=len(history), lead=t-s,
                             error=float(np.linalg.norm(speed-pred)), won=j < game['returns']))
            if role in ('carry', 'cold'):
                history.append((key, speed))
    return rows


def effects(stats, games):
    result = {}
    a = stats['carry']
    for name in ROLES[1:]:
        b = stats[name]
        delta = np.subtract(a['scores'], b['scores'])
        trimmed = int(delta.sum()-delta.max(initial=0))
        passed = trimmed > 0 and a['median'] >= b['median'] and a['zeros'] <= b['zeros']
        if name == 'original':
            passed &= (a['median'] > b['median'] and
                       a['motion']['speed_jerk_ratio'][1] <= 1.10*b['motion']['speed_jerk_ratio'][1])
        result[name] = dict(net=int(delta.sum()), without_best=trimmed, delta=delta.tolist(),
            longer=int((delta > 0).sum()), shorter=int((delta < 0).sum()),
            first=[old.review.checks.earlier.first(x, y) for x, y in zip(games['carry'], games[name], strict=True)],
            passed=bool(passed))
    return result


def verify(games, files):
    from scripts.experimental import tt1188_switch_witness as w
    files.add(Path(w.__file__))
    seen = set()
    unique, steps, cpu = 0, 0, 0.
    for k, expected in enumerate(witness.groups(list(games.values()))):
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
                assert witness.prior.same_physics(g, games[ROLES[refs[0]]][i])
                assert g['complete'] and g['points'][-1]['reason'] == 'arm_fault'
                assert g['returns'] == len(g['requests'])-1 == r['proof'][-1]['count']['closing']
                for p, check in zip(g['points'], r['proof'], strict=True):
                    assert check['events'] == w.digest_json(p['events'])
                    assert check['placements'] == w.digest_json(p['placements'])
                    assert check['count']['closing'] == p['closing_count']
    assert len(seen) == 96
    return unique, steps, cpu


def main():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__), ROOT/'sources.json.gz'}
    files.update(Path(m.__file__) for m in (proof, witness, witness.prior, witness.verify, earlier, run,
        old, old.wrist, old.wrist.old, old.review, old.review.checks, old.review.checks.earlier,
        old.review.checks.audit, old.review.checks.audit.audit, old.review.checks.audit.timing))
    assert all(digest(k) == v for k, v in _read(ROOT/'sources.json.gz').items())
    deck = train.load(DECK, files)['deck']
    bank, excluded, _ = train.training(files)
    assert not excluded.intersection(map(int, deck['fingerprints']))
    prior = run.practice(train.load(run.PRACTICE, files)['games'], bank)
    cpu = 0.
    games, stats, updates = {}, {}, {}
    for i, role in enumerate(ROLES):
        data = train.load(proof.play(i), files)
        assert data['role'] == role
        cpu += data['cpu']
        gs = games[role] = data['games']
        assert [g['points'][0]['card'] for g in gs] == deck['assessment'] and len(gs) == 24
        earlier.audit(gs, 'carry', None, 0)
        updates[role] = audit(gs, role, prior, bank)
        s = stats[role] = old.review.summary(gs)
        s['motion'] = old.motion(gs)
        print(role, s['scores'], s['total'], s['median'], s['zeros'], s['halves'], len(updates[role]))
    comparisons = effects(stats, games)
    unique, steps, extra = verify(games, files)
    _write(ROOT/'results.json', dict(stats=stats, comparisons=comparisons, updates=updates, unique=unique,
        prior=len(prior), steps=steps, cpu=cpu+extra+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

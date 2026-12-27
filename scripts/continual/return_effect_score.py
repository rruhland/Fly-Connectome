"""CL1846. Recreate the decisions without the simulator and compare exact pairs."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from . import return_effect_native as run
from .return_effect_native import OUT, ROOT, ROLES, LEARNING, policy, scoring, read, pins, digest, cpu

RESULT = ROOT / 'results.json'


def compare(rows, actor, reference):
    gains = losses = new_touches = 0
    starts = Counter()
    changes = []
    for r in rows:
        a, b = (r['index'][k] for k in (actor, reference))
        delta = int(r['wins'][0][a])-int(r['wins'][0][b])
        starts[r['panel'], r['i']] += delta
        if delta:
            gains += int(delta > 0)
            losses += int(delta < 0)
            new_touches += int(delta > 0 and not r['hits'][0][b])
            changes.append(dict(panel=r['panel'], i=r['i'], j=r['j'], delta=delta,
                                wins=np.asarray(r['wins'])[:, [b, a]].sum(0).tolist()))
    net = gains-losses
    return dict(gains=gains, losses=losses, net=net, omit=net-max(0, *starts.values()),
                new_touches=new_touches, changed=changes,
                different=sum(r['index'][actor] != r['index'][reference] for r in rows))


def tracking(rows):
    chosen = [r for r in rows if r['deadline'] < len(r['q'][0])]
    seen = Counter()
    first = []
    for r in chosen:
        key = r['panel'], r['i']
        if seen[key] < 5:
            first.append(r)
        seen[key] += 1
    def evaluate(role, selected):
        diff = [np.subtract(r['details'][role]['forecast'], r['q'][0][r['deadline']]) for r in selected]
        return float(np.mean(np.abs(diff))*1000.)
    return dict(n=len(chosen), early_n=len(first), stats={role: dict(
        mae_mrad=evaluate(role, chosen), first=evaluate(role, chosen[:1]), early=evaluate(role, first))
        for role in (*LEARNING, 'wrong')})


def summary(rows, roles=ROLES):
    stats = {}
    active = [r for r in rows if len(r['tapes']) > 1]
    for role in roles:
        win = scoring.awards(rows, 'wins', role)
        hit = scoring.awards(rows, 'hits', role)
        stats[role] = dict(legal=int(win[:, 0].sum()), contacts=int(hit[:, 0].sum()),
                           stable=int(win.min(1).sum()), heights=win.sum(0).tolist(),
                           first6=int(win[[r['i'] < 6 for r in rows], 0].sum()),
                           control=compare(rows, role, 'ordinary'),
                           movement=scoring.movement(active, role) if active else None)
    return dict(n=len(rows), activated=sum(r['k'] is not None for r in rows),
                premature=sum(r['k'] is not None and r['k'] < r['bounce'] for r in rows),
                active=len(active), reruns=sum(len(r['wins'])*len(r['tapes']) for r in active),
                stats=stats)


def verify(data, files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update({Path(__file__), Path(body.__file__), body.MODEL, scoring.SHIFT, OUT,
                  Path(scoring.__file__), Path(run.__file__), *map(Path, data['pins'])})
    assert all(digest(k) == h for k, h in data['pins'].items())
    assert data['heights'] == run.HEIGHTS and data['roles'] == list(ROLES)
    games, _, public = run.public_cases(files)
    with np.load(scoring.SHIFT) as z:
        shift = z['shift']
    arm = body.Arm()
    limits = np.array(data['limits'])
    prior = run.tracking.practice(games)
    panel = None
    for r, record in zip(data['rows'], public):
        if panel != record['panel']:
            history = policy.BodyHistory(prior)
            panel = record['panel']
        proposal, tapes = run.choices(record, history, limits, arm, shift)
        assert proposal == {k: r[k] for k in proposal}
        np.testing.assert_array_equal(tapes, r['tapes'])
        assert r['steps'] == [len(v) for v in r['q']]
        assert len(r['wins']) == (9 if len(set(r['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        for u, v in zip(record['earlier']['wins'], r['wins']):
            assert u[0] == v[0]
        if r['k'] is not None:
            k = r['k']
            for role in r['details']:
                j = r['index'][role]
                assert r['tapes'][0][:k] == r['tapes'][j][:k]
                assert r['q'][0][:k+1] == r['q'][j][:k+1]
        run.update(history, r, record, limits)
    return len(public)


def decide(panels, combined, contrasts, learn):
    stats = combined['stats']
    gates = {}
    for other in ('ordinary', 'previous'):
        g = contrasts[other]
        gates[other+'_loss'] = not g['losses']
        gates[other+'_omit'] = g['omit'] > 0
        gates[other+'_stable'] = stats['carry']['stable'] >= stats[other]['stable']
        for code in ('1829', 'prior'):
            table = panels.get(code, {}).get('stats', {})
            gates[other+'_'+code] = bool(table) and table['carry']['legal'] > table[other]['legal']
    for key in ('jerk', 'rapid_rate'):
        gates[key] = stats['carry']['movement']['measured'][key] <= stats['ordinary']['movement']['measured'][key]
    scores = learn['stats']
    retained = {r: scores['carry']['early'] <= .90*scores[r]['early'] and contrasts[r]['omit'] > 0
                for r in ('frozen', 'cold', 'reset')}
    return gates, retained


def main():
    files = set()
    data = read(OUT)
    required = verify(data, files)
    rows = data['rows']
    panels = {}
    for name, ids in [('1829', [1829]), ('914', [914]), ('1102', [1102]), ('prior', [914, 1102])]:
        group = [r for r in rows if r['panel'] in ids]
        if group:
            panels[name] = summary(group)
    combined = summary(rows)
    contrasts = {role: compare(rows, 'carry', role) for role in ROLES if role != 'carry'}
    errors = tracking(rows)
    gates, learning = decide(panels, combined, contrasts, errors)
    gates['complete'] = required == len(rows)
    out = dict(panels=panels, combined=combined, contrasts=contrasts, error=errors,
               gates=gates, learning=learning, advance=all(gates.values()),
               retained=all(gates.values()) and all(learning.values()), pins=pins(files),
               native_cpu=data['cpu'], cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(out, f, allow_nan=False, indent=2)
        f.write('\n')
    print(gates, learning, cpu())


if __name__ == '__main__':
    main()

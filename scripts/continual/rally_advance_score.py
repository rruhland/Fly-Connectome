"""CL1819. Audit public reissues, forecasts, paired games and movement."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from . import rally_advance_native as play, timing_motion as local
from .rally_advance_native import (ROOT, ROLES, BASELINES, OUT, audit, replay, reference,
                                   policy, cpu, read, digest, pins)
from . import stroke_replication_score as optical, center_panel_score as stats

RESULT = ROOT/'results.json'


def contrasted(a, b):
    """Use complete arm games and first changed movement at the same incoming shot."""
    rows = []
    clips = [[], []]
    for i, (g, h) in enumerate(zip(a, b, strict=True)):
        d = audit.compare(g, h)
        row = dict(i=i, **d)
        rows.append(row)
        if d['first'] is None:
            continue
        assert d['matched']
        t = d['first']
        req = d['leg']
        before = 0
        for point in g['points']:
            before += len(point['actions'])
            if t < before:
                break
            req += point['offers']
        x, y = g['requests'][req], h['requests'][req]
        assert x['tick'] == y['tick'] and x['choice']['f'] == y['choice']['f']
        k = t-x['tick']
        row.update(k=k, gains=[m['revision']['gain'] for m in (x, y)])
        if k < 0:
            row['source'] = 'preparation'
        elif any(v['k'] <= k for m in (x, y) for v in m['revision'].get('advance', [])):
            row['source'] = 'revision'
        else:
            assert k == policy.camera.K and row['gains'][0] != row['gains'][1]
            row['source'] = 'scalar'
        for p, q in zip(g['points'], h['points']):
            if t < len(p['actions']):
                interval = local.intervals(p, q, t, d['leg'])['stroke']
                row['interval'] = interval
                clips[0].append(local.clip(p, interval))
                clips[1].append(local.clip(q, interval))
                break
            assert len(p['actions']) == len(q['actions'])
            t -= len(p['actions'])
        else:
            raise AssertionError('no differing point')
    by = {key: audit.summarize([r for r in rows if r.get('source') == key])
          for key in ('preparation', 'revision', 'scalar') if any(r.get('source') == key for r in rows)}
    return dict(**audit.summarize(rows), rows=rows, by=by,
                matched_motion=[local.motion(part) for part in clips if part])


def measurements(games, role, prior):
    """Reconstruct each update, with frozen and raw shadows on exactly the same receipts."""
    memory = deepcopy(prior)
    rows = []
    for i, g in enumerate(games):
        obs = [x[1] for p in g['points'] for x in p['obs']]
        shots = stats.audit.breakdown(g)
        for j, (req, shot) in enumerate(zip(g['requests'], shots, strict=True)):
            r = req['revision']
            t = req['tick']
            samples = []
            recorded = r.get('advance', [])
            if shot['leg']:
                for k in range(1, policy.camera.K+1):
                    sample = policy.event(obs[t:t+k+1])
                    if sample is None:
                        continue
                    raw, key = sample
                    # Two reference estimates on these same camera packets.
                    # Rolling is measured only after the ordinary read-four revision.
                    initial = np.asarray(req['choice']['f'])
                    candidate = initial+r['gain']*(r['weight']*np.asarray(r['delta']))
                    rolling = candidate if r['length'] <= 4 and candidate[2] > 0 else initial
                    forecasts = dict(raw=raw, frozen=prior.read(sample), carry=memory.read(sample),
                                     initial=initial, rolling=rolling)
                    rec = recorded[len(samples)]
                    assert rec == dict(k=k, n=memory.n if role == 'carry' else prior.n,
                                       raw=raw.tolist(), key=key.tolist(), forecast=forecasts[role].tolist())
                    row = dict(i=i, j=j, age=r['length'], k=k, n=memory.n, legal=shot['legal'],
                               time=rec['forecast'][2], at=r.get('learned_at'))
                    if 'later' in r:
                        assert r['learned_at'] > policy.camera.K
                        error = {name: (f-r['later'])/policy.camera.SCALE for name, f in forecasts.items()}
                        row['error'] = {name: v.tolist() for name, v in error.items()}
                    rows.append(row)
                    samples.append(sample)
            assert len(samples) == len(recorded)
            memory.write(samples, r.get('later'))
    errors = [r['error'] for r in rows if 'error' in r]
    forecasts = {}
    for name in (*ROLES, 'initial', 'rolling'):
        if errors:
            values = np.abs([e[name] for e in errors])
            forecasts[name] = dict(mean=float(values[:, :3].mean()),
                first_five=float(values[:5, :3].mean()), mae=(values.mean(0)*policy.camera.SCALE).tolist())
    return dict(rows=rows, labeled=len(errors), different=len(set((r['i'], r['j']) for r in rows)),
                games=len(set(r['i'] for r in rows)), learned=memory.n-prior.n, forecast=forecasts,
                eligible=Counter(r['k'] for r in rows))


def aggregate(games):
    checks = [audit.judge(g) for g in games]
    data = stats.statistics(games)
    data.update(commands=sum(len(p['actions']) for g in games for p in g['points']),
                motion=audit.motion(games), fallback=sum(r['fallback'] for r in checks),
                replies=data['later'][0]/data['total'] if data['total'] else None)
    for item in data['motion'].values():
        item['absolute'] = item['jerk']*item['rms']
    # Reused trajectories include prior hardware timings, not this actor's runtime.
    for key in ('loop', 'policy'):
        data.pop(key)
    return data


def decision(scores, effects):
    tests = {}
    for role in ROLES:
        a, b = scores[role], scores['fixed']
        g = effects[role]['fixed']
        gates = dict(median=all(a['median'] > scores[r]['median'] for r in BASELINES),
                     total=all(effects[role][r]['trimmed'] > 0 for r in BASELINES),
                     openings=a['zeros'] == 0, gain=g['direct_gain'] > 0, lost=g['direct_loss'] == 0)
        for name in ('absolute', 'rapid_rate'):
            gates[name] = a['motion']['measured'][name] <= b['motion']['measured'][name]
        tests[role] = dict(gates=gates, candidate=all(gates.values()))
    errors = scores['carry']['optics']['forecast']
    transfer = {r: scores['carry']['median'] > scores[r]['median']
                and effects['carry'][r]['trimmed'] > 0 and bool(errors)
                and errors['carry']['mean'] < errors[r]['mean'] for r in ('frozen', 'raw')}
    return dict(players=tests, retained=all(transfer.values()), controls=transfer)


def report():
    from . import intercept_games as study
    from scripts.experimental import tt462_streak_witness as oracle

    source = read(OUT)
    assert all(digest(k) == v for k, v in source['pins'].items())
    branches = {key: ROOT/f'{key}.json.gz' for key in source['branches']}
    assert all(digest(p) == source['branches'][key] for key, p in branches.items())
    files = {*map(Path, source['pins']), *branches.values(), OUT, Path(__file__)}
    files.update(Path(m.__file__) for m in (local, optical, oracle, stats, stats.audit, stats.audit.audit))
    deck, old, locked = reference.roster()
    prior = policy.practice(old)
    n = len(source['rows'])//len(ROLES)
    assert n and (n == 24 or source['stop'])
    roles = (*BASELINES, *ROLES)
    results = {r: [] for r in roles}
    with study.context():
        players = {r: play.player(r, old) if r in ROLES else reference.player(r, old) for r in roles}
        for i, card in enumerate(deck['assessment'][:n]):
            known = {r: play.source(r, i, locked) for r in BASELINES}
            for role in roles:
                a = players[role]
                if role in ROLES:
                    row = source['rows'][len(ROLES)*i+ROLES.index(role)]
                    assert row['i'] == i and role == row['role'] and row['before'] == play.snapshot(a)
                    key = row['source']
                    if key not in known:
                        known[key] = read(branches[key])
                    game = dict(known[key], requests=row['requests'], history=row['after']['lessons'])
                    if row['first'] is not None:
                        replay.check_prefix(known['fixed'], game, row['first'])
                else:
                    game = known[role]
                assert game['points'][0]['card'] == card
                for j, point in enumerate(game['points']):
                    offer, shot = oracle.required_serve(deck, i, j)
                    assert offer == point['card'] and shot == point['shot']
                a.begin((-1, 1)[i % 2])
                assert replay.reissue(a, game, source['ready']) is None
                assert game['requests'] == a.requests and game['history'] == a.player.memory.n
                if role in ROLES:
                    assert row['after'] == play.snapshot(a)
                results[role].append(game)
    scores = {}
    for role, games in results.items():
        scores[role] = s = aggregate(games)
        s['gain_history'] = optical.audit(games, 'carry', None, 0)
        if role in ROLES:
            s['optics'] = measurements(games, role, prior)
        print(role, s['scores'], s['total'], s['median'], flush=True)
    effects = {role: {k: contrasted(results[role], results[k]) for k in roles if role != k}
               for role in ROLES}
    for role in ROLES:
        print(role, {k: v['net'] for k, v in effects[role].items()}, flush=True)
    cutoff = None
    if 'extension' in source:
        k = source['extension']['rows']//len(ROLES)
        partial = {r: games[:k] for r, games in results.items()}
        totals = {r: aggregate(games) for r, games in partial.items()}
        for r in ROLES:
            totals[r]['optics'] = measurements(partial[r], r, prior)
        comparisons = {r: {other: contrasted(partial[r], partial[other]) for other in roles if r != other}
                       for r in ROLES}
        cutoff = dict(n=k, scores=totals, effects=comparisons, decision=decision(totals, comparisons),
                      **source['extension'])
    return dict(n=n, stop=source['stop'], new=len(branches), practice=prior.n, cutoff=cutoff,
                scores=scores, effects=effects, decision=decision(scores, effects), pins=pins(files),
                active_cpu=source['cpu'], cpu=cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    result = report()
    with RESULT.open('x') as f:
        json.dump(result, f, allow_nan=False, default=lambda x: x.tolist())
        f.write('\n')
    print(result['decision'], cpu())

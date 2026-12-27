"""CL1852. Reconstruct the regression, first changed offer and early forecast losses."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from . import rally_carry_native as run, timing_motion as local
from .rally_carry_native import policy, audit, cpu, ROLES, ROOT, OUT, LOCK, read, digest, pins, replay

RESULT = ROOT / 'results.json'


def observation(req, obs):
    """Recalculate the two forecasts and evidence strength from received packets."""
    z = req['revision']
    t = req['tick']
    delta, w = policy.feedback.change(obs[t][1], obs[t+4][1])
    np.testing.assert_array_equal(delta, z['delta'])
    assert w == z['weight']
    if 'later' not in z:
        return
    at = z['learned_at']
    k, f = policy.feedback.cam.measurement([o[1] for o in obs[t:t+at+1]])
    assert k == at and k >= 4
    np.testing.assert_array_equal(f, z['later'])
    x = (w*delta[:3])/policy.feedback.SCALE
    y = (f[:3]-req['choice']['f'][:3])/policy.feedback.SCALE
    return x, y


def refit(old, requests, history, game, role):
    """Independent batch-form scalar fit at each request."""
    obs = [o for p in game['points'] for o in p['obs']]
    xy, xx = [], []
    last = old.last
    for req in requests:
        v = req['revision']
        assert req['history'] == len(xx)
        slope = np.clip((old.cross+sum(xy))/(old.norm+sum(xx)), 0., 1.5)
        assert abs(v['gain']-slope) < 1.e-12
        if v['changed']:
            assert v['length'] <= 4 and v['weight'] > 0
        datum = observation(req, obs)
        if datum is not None and role != 'fixed':
            x, y = datum
            xy.append(float(x@y))
            xx.append(float(x@x))
            last = np.clip(xy[-1]/(1.+xx[-1]), 0., 1.5)
    assert history == len(xx)
    return old.cross+sum(xy), old.norm+sum(xx), last


def verify(data, files, template, oracle):
    lock = json.loads(LOCK.read_bytes())
    assert digest(LOCK) == data['lock']
    assert all(digest(k) == v for k, v in lock['pins'].items())
    files.update({Path(__file__), OUT, LOCK, Path(local.__file__), Path(oracle.__file__), *map(Path, lock['pins'])})
    expected = list(policy.schedule())
    assert lock['rows'] == [list(v) for v in expected]
    if data['stop']:
        assert tuple(data['stop'][:3]) == expected[len(data['rows'])]
    decks = {k: json.loads(v.read_bytes())['deck'] for k, v in policy.DECK.items()}
    history = policy.donors()
    assert lock['priors'] == {k: policy.snapshot(v) for k, v in history.items()}
    groups, states, records = {}, {}, {}
    count = 0
    for r, item in zip(data['rows'], expected[:len(data['rows'])], strict=True):
        panel, i, role = item
        assert item == (r['panel'], r['i'], r['role'])
        key = r['key']
        state = policy.start(history, states.get((panel, role)), role)
        assert r['before'] == policy.snapshot(state)
        if key not in records:
            path = ROOT/f'{key}.json.gz'
            assert key == f'{panel}-{i}-{role}' and digest(path) == data['branches'][key]
            files.add(path)
            records[key] = read(path)
            for j, p in enumerate(records[key]['points']):
                card, shot = oracle.required_serve(decks[panel], i, j)
                assert card == p['card'] and np.array_equal(shot, p['shot'])
        g = dict(records[key], requests=r['requests'], history=r['history'], key=key)
        assert key.startswith(f'{panel}-{i}-')
        for previous, k in r['differences'].items():
            replay.check_prefix(records[previous], g, k)
        audit.judge(g)
        agent = policy.player(template, state, role, i)
        assert replay.reissue(agent, g, lock['ready']) is None
        assert agent.requests == r['requests'] and agent.player.memory.n == r['history']
        assert r['after'] == policy.snapshot(agent.player.gain)
        fit = refit(state, agent.requests, r['history'], g, role)
        np.testing.assert_allclose(fit, [r['after'][k] for k in ('cross', 'norm', 'last')], rtol=1.e-12)
        states[panel, role] = agent.player.gain
        groups.setdefault((panel, i), {})[role] = g
        count += sum(len(p['actions']) for p in g['points'])
    assert set(records) == set(data['branches'])
    return groups, count


def forecast(groups, history):
    """Predict on a common carried path, label only after measurement."""
    rows = []
    old = {}
    for (panel, i), group in groups.items():
        states = {k: policy.start(history, old.get((panel, k)), k) for k in ROLES}
        for j, req in enumerate(group['carry']['requests']):
            v = req['revision']
            assert v['gain'] == states['carry'].read()
            if 'later' not in v:
                continue
            estimates = {k: s.read() for k, s in states.items()}
            estimates.update(unit=1., none=0.)
            x = np.array(v['delta'][:3])*v['weight']/policy.feedback.SCALE
            y = np.subtract(v['later'][:3], req['choice']['f'][:3])/policy.feedback.SCALE
            errors = {k: float(np.abs(y-gain*x).mean()) for k, gain in estimates.items()}
            can = v['length'] <= 4 and bool(np.any(x))
            rows.append(dict(panel=panel, i=i, j=j, weight=v['weight'], can=can,
                             errors=errors, estimates=estimates))
            for k, s in states.items():
                if k != 'fixed':
                    policy.update(s, req, False)
        old.update({(panel, k): s for k, s in states.items()})
    return rows


def accuracy(rows):
    out = {}
    for subset in ('all', 'actionable'):
        games = {}
        for r in rows:
            if subset == 'all' or r['can']:
                games.setdefault((r['panel'], r['i']), []).append(r['errors'])
        if not games:
            out[subset] = None
            continue
        detail = {}
        for k in (*ROLES, 'unit', 'none'):
            err = [[r[k] for r in g] for g in games.values()]
            detail[k] = dict(first=float(np.mean([v[0] for v in err])),
                             early=float(np.mean([np.mean(v[:5]) for v in err])),
                             all=float(np.mean([np.mean(v) for v in err])))
        out[subset] = dict(detail=detail, starts=len(games), n=sum(map(len, games.values())),
                           early_n=sum(min(len(v), 5) for v in games.values()))
    return out


def scores(groups, role):
    games = [g[role] for g in groups.values()]
    seq = [g['returns'] for g in games]
    grades = [audit.judge(g) for g in games]
    requests = [r['revision'] for g in games for r in g['requests']]
    return dict(total=sum(seq), median=float(np.median(seq)), scores=seq, zero=seq.count(0), best=max(seq),
                first=sum(g[role]['returns'] for (_, i), g in groups.items() if i == 0),
                first3=sum(g[role]['returns'] for (_, i), g in groups.items() if i < 3),
                offers=sum(d['offers'] for d in grades), touched=sum(d['touch'] for d in grades),
                partner=sum(d['partner'] for d in grades), fallback=sum(d['fallback'] for d in grades),
                faults=dict(Counter(d['fault'] for d in grades)), changed=sum(r['changed'] for r in requests),
                labeled=sum('later' in r for r in requests), requests=len(requests),
                movement=local.motion([dict(points=[p]) for g in games for p in g['points']]))


def first(a, b, windows):
    """Match through the differing read, including the opening if it changes."""
    offset = 0
    for j, (p, q) in enumerate(zip(a['points'], b['points'])):
        assert all(p[k] == q[k] for k in ('card', 'shot', 'opening_count'))
        at = next((i for i, (u, v) in enumerate(zip(p['actions'], q['actions'])) if u != v), None)
        if at is None:
            assert all(p[k] == q[k] for k in ('actions', 'obs', 'events', 'placements'))
            offset += len(p['actions'])
            continue
        assert p['obs'][:at+1] == q['obs'][:at+1]
        leg = sum(e[0] for e in p['obs'][:at+1])-1
        assert leg >= 0
        req = [next(r for r in g['requests'] if r['tick'] == offset+at-4) for g in (a, b)]
        assert req[0]['choice']['f'] == req[1]['choice']['f']
        gains = [r['revision']['gain'] for r in req]
        assert gains[0] != gains[1] and all(r['revision']['length'] <= 4 for r in req)
        delivered = [r['placements']['delivered'] for r in (p, q)]
        u, v = (r[leg] for r in delivered)
        assert all(u[k] == v[k] for k in ('far_contact', 'near_bounce'))
        wins = [bool(r['near_landed']) for r in (u, v)]
        touched = [bool(r['near_contact']) for r in (u, v)]
        following = [bool(r[leg+1]['near_landed']) if len(r) > leg+1 else None for r in delivered]
        span = (max(0, at-2), min(at+21, len(p['actions']), len(q['actions'])))
        for bucket, point in zip(windows, (p, q), strict=True):
            bucket.append(local.clip(point, span))
        return dict(point=j, leg=leg, at=at, tick=offset+at, span=span, gains=gains, touched=touched,
                    wins=wins, direct=int(wins[0])-int(wins[1]), following=following,
                    norm=float(np.linalg.norm(np.subtract(p['actions'][at], q['actions'][at]))))
    assert len(a['points']) == len(b['points']) and a['returns'] == b['returns']
    return None


def compare(groups, role):
    rows, windows = [], ([], [])
    for (panel, i), group in groups.items():
        a, b = group['carry'], group[role]
        change = first(a, b, windows)
        rows.append(dict(panel=panel, i=i, keys=[a['key'], b['key']], change=change,
                         delta=a['returns']-b['returns'], lost_opening=bool(b['returns'] and not a['returns'])))
    changes = [r['change'] for r in rows if r['change']]
    d = [r['delta'] for r in rows]
    saved = sum(c['direct'] > 0 for c in changes)
    lost = sum(c['direct'] < 0 for c in changes)
    diag = [int(c['following'][0])-int(c['following'][1]) for c in changes if None not in c['following']]
    return dict(rows=rows, changed=len(changes), saved=saved, lost=lost, later=sum(d)-saved+lost,
                net=sum(d), omitted=sum(d)-max(0, *d), longer=sum(k > 0 for k in d),
                shorter=sum(k < 0 for k in d), displaced=sum(r['lost_opening'] for r in rows),
                next_n=len(diag), next_net=sum(diag),
                windows=[local.motion(v) for v in windows] if changes else None)


def report(groups):
    return dict(scores={k: scores(groups, k) for k in ROLES},
                vs={k: compare(groups, k) for k in ROLES[1:]})


def gates(combined, panels, forecasts):
    metrics = ('rapid_rate', 'jerk')
    scores = combined['scores']
    decision = {}
    for k, c in combined['vs'].items():
        get = lambda r: scores[r]['movement']['measured']
        d = dict(omit=c['omitted'] > 0, opening=c['displaced'] == 0, direct=c['saved'] > c['lost'],
                 panels=len(panels) == 2 and all(p['vs'][k]['net'] >= 0 for p in panels.values()),
                 whole=all(get('carry')[m] <= get(k)[m] for m in metrics))
        d['windows'] = bool(c['windows']) and all(
            c['windows'][0]['measured'][m] <= c['windows'][1]['measured'][m] for m in metrics)
        decision[k] = dict(checks=d, passed=all(d.values()))
    a = forecasts['all']['detail']
    ok = all(a['carry']['early'] <= .9*a[k]['early'] for k in ('fixed', 'reset'))
    return dict(play=decision, forecast=ok)


def score():
    from scripts.experimental import tt462_streak_witness as oracle
    from . import intercept_games as study
    data = read(OUT)
    files = set()
    with study.context():
        groups, commands = verify(data, files, study.game.player(None, 'carry'), oracle)
    complete = {item: g for item, g in groups.items() if len(g) == len(ROLES)}
    pending = {g['key']: g['returns'] for k in groups if k not in complete for g in groups[k].values()}
    all_rows = report(complete)
    panels = {p: report({k: g for k, g in complete.items() if k[0] == p}) for p in policy.DECK
              if any(k[0] == p for k in complete)}
    rows = forecast(complete, policy.donors())
    forecasts = accuracy(rows)
    decisions = gates(all_rows, panels, forecasts)
    print(len(complete), commands, data['stop'], [v['total'] for v in all_rows['scores'].values()],
          [(v['changed'], v['saved'], v['lost']) for v in all_rows['vs'].values()], cpu(), flush=True)
    if data['stop'] or len(complete) == 16:
        output = dict(n=len(complete), branches=len(data['branches']), commands=commands, stop=data['stop'],
                      pending=pending, combined=all_rows, panels=panels, estimates=rows, forecasts=forecasts,
                      gates=decisions, pins=pins(files), native_cpu=data['cpu'], cpu=cpu())
        with RESULT.open('x') as f:
            json.dump(output, f, indent=2, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    score()

"""CL1897. Match opening commands, individual awards and optical histories."""
import json
from pathlib import Path
import sys

import numpy as np

from . import rally_sensitivity as probe, rally_sensitivity_panel as panel
from .rally_advance_native import cpu, digest, pins, read, replay, reference, audit, start

PLAN = probe.ROOT/'LEARNING.md'
LOCK = '40497c63e29a1be5958c5cafa691ebcdf8a6809b3dddcbc77f929e2a101a7817'


def offers(game):
    offset = 0
    for p in game['points']:
        for shot in p['placements']['delivered']:
            yield p, shot, offset
        offset += len(p['obs'])


def paid(game):
    details = list(offers(game))
    assert len(details) == len(game['requests'])
    flags = [s['near_landed'] for _, s, _ in details]
    assert sum(flags) == game['returns'] and not flags[-1] and all(flags[:-1])
    return details


def opening(active, zero):
    first, baseline = map(paid, (active, zero))
    p, shot, off = first[0]
    b, base, start_at = baseline[0]
    tick = active['requests'][0]['tick']
    assert off == start_at and tick == zero['requests'][0]['tick']
    replay.check_prefix(zero, active, tick)
    assert all(shot[k] == base[k] for k in ('near_bounce', 'far_contact'))
    begin = tick-off
    # Stop at the last sample before either initial contact.
    end = min(s['near_contact']['step'] if s['near_contact'] else len(pt['obs'])
              for pt, s in ((p, shot), (b, base)))
    d = np.subtract([v[2:] for v in p['obs'][begin:end]],
                    [v[2:] for v in b['obs'][begin:end]])/probe.COUNT
    record = dict(legal=shot['near_landed'], peak_q=float(abs(d[:, 0, 0]).max()),
                  peak_ref=float(abs(d[:, 1, 0]).max()), six=float(d[probe.WIDTH, 1, 0]),
                  direct=int(shot['near_landed'])-int(base['near_landed']))
    if len(first) > 1 and len(baseline) > 1:
        a, y = first[1][1], baseline[1][1]
        mm = np.linalg.norm(np.subtract(a['near_bounce']['ball'][:2], y['near_bounce']['ball'][:2]))*1000
        record.update(same_target=a['target'] == y['target'], bounce_mm=float(mm),
                      next_legal=a['near_landed'], next_contact=a['near_contact'] is not None,
                      next_net=int(a['near_landed'])-int(y['near_landed']))
    return record


def verify(actor, i, game, sign, ready, row=None):
    active = start(actor, i)
    if sign:
        assert row['before'] == reference.state(active, 'fixed')
        changes = probe.instrument(active, sign)
    assert replay.reissue(active, game, ready) is None
    assert active.requests == game['requests']
    if sign:
        assert reference.state(active, 'fixed') == row['after']
        assert changes == row['shifts']
    frozen = start(actor, i)
    if sign:
        probe.instrument(frozen, sign)
    frozen.player.gain.update = lambda *args: None
    mismatch = replay.reissue(frozen, game, ready)
    detail = paid(game)
    before_next_contact = None
    if len(detail) >= 2:
        p, s, offset = detail[1]
        end = offset+(s['near_contact']['step'] if s['near_contact'] else len(p['obs']))
        before_next_contact = mismatch is not None and mismatch < end
    first_leg = None if mismatch is None else sum(q['tick'] <= mismatch for q in game['requests'])-1
    return dict(i=i, sign=sign, returns=game['returns'], verdict=audit.judge(game),
                frozen_mismatch=mismatch, frozen_leg=first_leg, by_next_contact=before_next_contact,
                lessons=active.player.memory.n-actor.player.memory.n,
                commands=sum(len(p['actions']) for p in game['points']))


def compare(values, base):
    d = np.subtract(values, base)
    return dict(net=int(d.sum()), longer=int((d > 0).sum()), shorter=int((d < 0).sum()),
                gains=int(d[d > 0].sum()), losses=int(-d[d < 0].sum()),
                omit_best=int(d.sum()-max(0, d.max())))


def summary(rows, games):
    triples = [[r for r in rows if r['i'] == i] for i in range(6)]
    pairs = [q for q in triples if len(q) == 3]
    if not pairs:
        return dict(n=0)
    n = len(pairs)
    assert all([r['sign'] for r in q] == [0, -1, 1] for q in pairs)
    touched = [r for q in pairs for r in q if r['sign']]
    all_open = all(r['opening']['legal'] for r in touched)
    nexts = [r['opening'] for r in touched if 'same_target' in r['opening']]
    scores = np.array([[r['returns'] for r in q] for q in pairs])
    spans = np.ptp(scores, axis=1)
    result = dict(n=n, scores=scores.tolist(), spans=spans.tolist(),
                  minus=compare(scores[:, 1], scores[:, 0]), plus=compare(scores[:, 2], scores[:, 0]),
                  large=int((spans >= 3).sum()), openings=all_open,
                  fragile=bool(n >= 3 and all_open and 2*(spans >= 3).sum() >= n),
                  nexts=len(nexts), same_target=sum(o['same_target'] for o in nexts),
                  next_saved=sum(o['next_net'] == 1 for o in nexts),
                  next_lost=sum(o['next_net'] == -1 for o in nexts),
                  opening_q=np.percentile([r['opening']['peak_q'] for r in touched], [0, 50, 100]).tolist(),
                  opening_ref=np.percentile([r['opening']['peak_ref'] for r in touched], [0, 50, 100]).tolist(),
                  frozen_identical=sum(r['frozen_mismatch'] is None for q in pairs for r in q),
                  frozen_triples=[q[0]['i'] for q in pairs if all(r['frozen_mismatch'] is None for r in q)],
                  motion={})
    same = [o['bounce_mm'] for o in nexts if o['same_target']]
    if same:
        result['bounce_mm'] = np.percentile(same, [0, 50, 100]).tolist()
    for sign in (0, -1, 1):
        result['motion'][sign] = audit.motion([games[q[0]['i'], sign] for q in pairs])
    return result


def main():
    from . import intercept_games as motor
    from scripts.experimental import tt462_streak_witness as oracle

    if probe.RESULT.exists():
        raise FileExistsError(probe.RESULT)
    data = read(probe.OUT)
    assert not data['stop'] or data['stop'][2] in ('incomplete', 'launch')
    assert digest(PLAN) == LOCK
    assert all(digest(k) == v for k, v in data['pins'].items())
    assert [(r['i'], r['sign']) for r in data['rows']] == [
        (i, sign) for i in range(6) for sign in (-1, 1)][:len(data['rows'])]
    files = {Path(__file__), PLAN, probe.OUT, panel.REPORT, Path(oracle.__file__),
             Path(panel.__file__), *map(Path, data['pins'])}
    hist = json.loads(panel.REPORT.read_text())
    assert all(digest(k) == v for k, v in hist['pins'].items())
    ready = read(reference.path('fixed', 0))['ready']
    deck = json.loads(reference.DECK.read_text())['deck']
    old = read(reference.screen.PRACTICE)['games']
    rows, games = [], {}
    with motor.context():
        actor = reference.player('fixed', old)
        for i in range(6):
            completed = [r for r in data['rows'] if r['i'] == i]
            if not completed:
                break
            base = read(reference.path('fixed', i))
            zero = games[i, 0] = base['game']
            assert reference.state(actor, 'fixed') == base['before']
            assert zero['returns'] == hist['rows'][i]['scores']['fixed']
            rows.append(verify(actor, i, zero, 0, ready))
            for r in completed:
                sign = r['sign']
                g = games[i, sign] = r['game']
                for j, point in enumerate(g['points']):
                    assert oracle.required_serve(deck, i, j) == (point['card'], point['shot'])
                a = verify(actor, i, g, sign, ready, r)
                a['opening'] = opening(g, zero)
                rows.append(a)
            actor.begin((-1, 1)[i % 2])
            assert replay.reissue(actor, zero, ready) is None
            assert reference.state(actor, 'fixed') == base['after']
    details = summary(rows, games)
    print({k: v for k, v in details.items() if k != 'motion'})
    with probe.RESULT.open('x') as f:
        json.dump(dict(rows=rows, summary=details, native_cpu=data['cpu'], stop=data['stop'],
                       pins=pins(files), cpu=cpu()), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()

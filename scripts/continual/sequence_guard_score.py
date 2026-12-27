"""CL1930. Separate normal-play intervention, carry, and return after handoff."""
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import sequence_guard_transfer as other, sequence_guard_complete as extension
from .sequence_guard_transfer import ROOT, games, screen, gate, base, read, digest, pins, cpu

OUT = ROOT/'results.json'


def compare_delivery(a, b):
    hits = [bool(x['near_landed']) for x in (a, b)]
    errors = {}
    for name in ('far_contact', 'near_bounce'):
        x, y = a[name], b[name]
        assert x['step'] == y['step']
        errors[name] = max(float(np.max(abs(np.subtract(x[key], y[key]))))
                           for key in ('ball', 'velocity', 'spin'))
    assert max(errors.values()) < 1.e-8
    return dict(before=hits[0], now=hits[1], errors=errors)


def contrast(row, old, new):
    i, first = row['i'], row['first']
    delta = new['returns']-old['returns']
    use = [v for v in row['trials'] if v['accept'] is not None]
    if first is None:
        assert old['returns'] == new['returns']
        return dict(i=i, delta=delta, cause='same')
    games.replay.check_prefix(old, new, first)
    if use and use[0]['tick'] == first:
        call = use[0]
        j = call['request']
        cause = 'guard'
    else:
        j, = [j for j, req in enumerate(new['requests']) if req['tick']+4 == first]
        assert old['requests'][j]['revision']['gain'] != new['requests'][j]['revision']['gain']
        call, cause = None, 'carry'
    old_event, new_event = [[d for p in g['points'] for d in p['placements']['delivered']][j]
                            for g in (old, new)]
    evidence = compare_delivery(old_event, new_event)
    if cause == 'carry':
        evidence['gains'] = [g['requests'][j]['revision']['gain'] for g in (old, new)]
        actions = [[v for p in g['points'] for v in p['actions']][first:first+4] for g in (old, new)]
        evidence['initial_peak'] = float(np.max(np.abs(np.subtract(*actions))))
        if evidence['before'] and evidence['now']:
            later = [[d for p in g['points'] for d in p['placements']['delivered']][j+1]
                     for g in (old, new)]
            evidence['next_bounce_mm'] = float(1000*np.linalg.norm(
                np.subtract(*(e['near_bounce']['ball'][:2] for e in later))))
    if call and 'handoff' in call:
        assert call['next_request'] == j+1
        after = new['requests'][j+1:]
        assert not after or after[0]['tick'] > call['handoff']
        assert len(use) == 1
        evidence.update(handed_back=True, later=max(0, new['returns']-j-1),
                        later_cues=len(after), duration=call['handoff']-first)
    return dict(i=i, delta=delta, cause=cause, first=first, j=j, call=call, **evidence)


def summarize(baseline, actual, rows):
    old = [g['returns'] for g in baseline]
    new = [g['returns'] for g in actual]
    diff = np.subtract(new, old)
    return dict(scores=[old, new], totals=[sum(old), sum(new)], medians=[float(np.median(x)) for x in (old, new)],
                maxima=[max(old), max(new)], longer=int(sum(diff > 0)), shorter=int(sum(diff < 0)),
                net=int(diff.sum()), trimmed=int(diff.sum()-max(0, *diff)),
                overrides=sum(r['cause'] == 'guard' for r in rows),
                gain_from_override=sum(r['delta'] for r in rows if r['cause'] == 'guard'),
                gain_from_carry=sum(r['delta'] for r in rows if r['cause'] == 'carry'),
                motion=[base.audit.motion(series) for series in (baseline, actual)])


def assess(study, data, primary, lessons, build, old, ready, radius):
    from . import stroke_replication_score as audit
    current = base.player('fixed', old)
    baseline, actual, rows = [], [], []
    issued = 0
    with patch.object(gate, 'select', partial(gate.select, radius=radius)):
        for i, r in enumerate(data['rows']):
            assert i == r['i'] and r['before'] == base.state(current, 'fixed')
            prior = read(base.path('fixed', i))['game']
            if r['source'] == 'native':
                g = data['changed'][str(i)]
            elif r['source'] == 'primary':
                g = primary['changed'][str(i)]
            else:
                g = read(base.path(r['source'], i))['game']
            player = games.match(current, i, lessons, build)
            assert games.replay.reissue(player, g, ready) is None
            assert player.trials == r['trials']
            assert base.state(player, 'fixed') == r['after']
            assert r['marks'] == base.audit.judge(g)
            assert (r['baseline'], r['count']) == (prior['returns'], g['returns'])
            if r['source'] == 'native':
                assert player.requests == g['requests']
            # Old action-equivalent records can have a different optical history.
            g = dict(g, requests=player.requests, history=player.player.memory.n)
            baseline.append(prior)
            actual.append(g)
            rows.append(contrast(r, prior, g))
            issued += sum(len(p['actions']) for p in g['points'])
            current = player.base
    trace = audit.audit(actual, 'carry', None, 0)
    return dict(rows=rows, reissued=issued, cues=len(trace), summary=summarize(baseline, actual, rows))


def verify_other(study, forks, lessons, build, data):
    issued, rows = 0, []
    for (panel, row, originals), r in zip(other.matches(), data['rows'], strict=True):
        assert panel == r['panel'] and row['t'] == r['t'] and row['i'] == r['i']
        player = other.agent(study, forks, originals, r['i'], lessons, build)
        point, = originals[r['i']]['points']
        obs, acts = point['obs'][:r['t']]+r['obs'], point['actions'][:r['t']]+r['actions']
        for u, (credit, x, q, ref) in zip(acts, obs, strict=True):
            assert np.array_equal(player.step(credit, x, np.asarray(q), np.asarray(ref)), u[:5])
            issued += 1
        assert player.trials == r['trials']
        old = point['placements']['delivered'][r['j']]
        def find(kind, side):
            return next(e for e in r['events'] if e['kind'] == kind and e.get('side') == side)
        awards = sum(e.get('side') == 1 and e['kind'] == 'legal_return' for e in r['events'])
        assert r['win'] == (awards == 2)
        compared = compare_delivery(old, dict(far_contact=find('contact', -1), near_bounce=find('bounce', 1),
                                             near_landed=r['win']))
        assert r['old'] == compared['before']
        rows.append(dict(panel=panel, i=r['i'], j=r['j'], tight=r['tight'], **compared))
    return dict(issued=issued, rows=rows)


def main():
    from . import intercept_games as study, stroke_replication_score as audit, recovery_forks as forks
    files = {Path(__file__), games.OUT, other.OUT, Path(other.__file__), other.PLAN, Path(audit.__file__),
             extension.OUT, Path(extension.__file__), extension.PLAN}
    lessons, build, deck, old, ready = games.roster(files)
    primary, transfer = read(games.OUT), read(other.OUT)
    secondary = read(extension.OUT)
    assert len(primary['rows']) == len(secondary['rows']) == 24
    assert secondary['rows'][:len(transfer['tight']['rows'])] == transfer['tight']['rows']
    for doc in (primary, transfer, secondary):
        assert all(digest(k) == h for k, h in doc['pins'].items())
        files.update(map(Path, doc['pins']))
    with study.context():
        result = {name: assess(study, data, primary, lessons, build, old, ready, size)
                  for name, data, size in [('primary', primary, 1.), ('tight', secondary, .5)]}
        result['other'] = verify_other(study, forks, lessons, build, transfer)
    result.update(pins=pins(files), cpu=cpu())
    with OUT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    for role in ('primary', 'tight'):
        print(role, result[role]['reissued'], {k: v for k, v in result[role]['summary'].items() if k != 'motion'})
    print(result['other'], result['cpu'])


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()

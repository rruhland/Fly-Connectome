"""CL1777. Matched active-game credit and motion, independent of simulator setup."""
from collections import Counter
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_reuse_native as job, rally_reuse_complete as complete
from .rally_reuse_native import screen, ROOT, read, digest, policy

REPORT = ROOT/'scores.json'
BASE = ('original', 'update', 'fixed')


def judge(g):
    wins = offers = partner = fallback = 0
    assert g['complete'] and g['points'][-1]['reason'] == 'arm_fault'
    for p in g['points']:
        assert p['opening_count'] == wins
        sides = [e['side'] for e in p['events'] if e['kind'] == 'legal_return']
        assert sides == [(-1)**k for k in range(len(sides))]
        wins += max(0, sides.count(1)-1)
        assert wins == p['closing_count'] and sides.count(-1) == p['offers']
        offers += p['offers']
        partner += int(p['reason'] == 'opponent_miss')
        fallback += sum(a.get('selected_index') not in (None, 0) for a in p['placements']['requested'])
    last = g['points'][-1]
    assert last['terminal']['winner'] == -1 and last['offers'] and wins == g['returns']
    return dict(offers=offers, partner=partner, fallback=fallback,
                fault=last['terminal']['reason'], touch=last['placements']['delivered'][-1]['near_contact'] is not None)


def compare(a, b):
    """Find the affected point and the first incoming ball after the earned receipt."""
    change = a['returns']-b['returns']
    count = 0
    for x, y in zip(a['points'], b['points']):
        assert x['shot'] == y['shot'] and x['card'] == y['card']
        at = next((i for i, (u, v) in enumerate(zip(x['actions'], y['actions'])) if u != v), None)
        if at is None:
            assert all(x[k] == y[k] for k in ('obs', 'actions', 'events', 'placements'))
            count += len(x['actions'])
            continue
        assert x['obs'][:at+1] == y['obs'][:at+1]
        leg = sum(o[0] for o in x['obs'][:at+1])-1
        assert leg > 0
        u, v = [p['placements']['delivered'][leg] for p in (x, y)]
        matched = all(u[k] == v[k] for k in ('far_contact', 'near_bounce'))
        win = [bool(p['near_landed']) for p in (u, v)]
        return dict(first=count+at, leg=leg, delta=change, matched=matched, wins=win,
                    direct=int(win[0])-int(win[1]) if matched else None)
    assert len(a['points']) == len(b['points']) and not change
    return dict(first=None, delta=0, direct=0)


def motion(games):
    aggregate = {}
    for key in ('issued', 'measured'):
        speed2 = jerk2 = intervals = derivatives = 0
        turns = np.zeros(5, dtype=int)
        rapid = np.zeros(5, dtype=int)
        variation = np.zeros(5)
        for game in games:
            for p in game['points']:
                v = np.array(p['actions'])[:, :5] if key == 'issued' else np.diff(
                    np.array([o[2] for o in p['obs']]), axis=0)
                signs = (v[:-1]*v[1:] < 0) & (np.minimum(abs(v[:-1]), abs(v[1:])) > .001)
                turns += signs.sum(axis=0)
                rapid += [sum(np.diff(np.flatnonzero(s)) <= 3) for s in signs.T]
                velocity = v*60 if key == 'measured' else v
                variation += np.abs(np.diff(velocity, axis=0)).sum(axis=0)
                speed2 += np.sum(velocity**2)
                jerk2 += np.sum((3600*np.diff(velocity, n=2, axis=0))**2)
                intervals += len(v)
                derivatives += len(v)-2
        aggregate[key] = dict(ticks=intervals, turns=turns.tolist(), rapid=rapid.tolist(),
                              variation=variation.tolist(), per_sec=float(variation.sum()*60/intervals),
                              rapid_rate=float(rapid.sum()*60/intervals), rms=float(np.sqrt(speed2/intervals/5)),
                              jerk=float(np.sqrt((jerk2/derivatives)/(speed2/intervals))))
    return aggregate


def lessons(rows, originals, bank):
    samples = policy.practice(read(screen.PRACTICE)['games'], bank)
    readers = {k: policy.Timing(samples, k) for k in ('update', 'fixed', 'reset')}
    for r in rows:
        reader = readers[r['role']]
        reader.start()
        g = originals[r['panel'], r['i']][r['role']]
        obs = [o for p in g['points'] for o in p['obs']]
        cues = {a['tick']: a for a in g['requests']}
        assert len(r['lessons']) == g['returns']
        for lesson, req in zip(r['lessons'], g['requests'][1:], strict=True):
            cue = req['tick']
            tick = cue-lesson['lead']
            packet = obs[tick][1]
            assert packet == lesson['packet'] and packet[4] < -.85 and tick not in cues
            estimate = reader.choose(packet)
            assert lesson['n'] == len(reader.pairs) and lesson['early'] == reader.early(estimate)
            np.testing.assert_array_equal(estimate, lesson['expected'])
            target = policy.waiting(bank, np.asarray(req['choice']['f']))
            np.testing.assert_array_equal(target, lesson['target'])
            reader.observe(packet, target)
        assert len(reader.pairs) == r['n']


def integrate(data):
    source = {k: read(path)['games'] for k, path in job.HISTORY.items()}
    games, records = {}, {}
    for r, item in zip(data['rows'], job.assignments()):
        panel, i, role = item
        assert item == (r['panel'], r['i'], r['role'])
        key = panel, i
        base = source[panel][i]
        group = games.setdefault(key, dict(original=base))
        group[role] = base if r['source'] == 'stock' else data['branches'][r['source']]
        assert compare(group[role], base)['first'] == r['first']
        records[key, role] = r
    sequence = list(job.assignments())
    assert data['blocked'] is None and len(data['rows']) == len(sequence) or (
        data['blocked'] and tuple(data['blocked'][:3]) == sequence[len(data['rows'])])
    lessons(data['rows'], games, screen.bank())
    return games, records


def summarize(diffs):
    deltas = [d['delta'] for d in diffs]
    gain = sum(d['direct'] == 1 for d in diffs)
    loss = sum(d['direct'] == -1 for d in diffs)
    return dict(net=sum(deltas), trimmed=sum(deltas)-max(0, *deltas),
                changed=sum(r['first'] is not None for r in diffs),
                unmatched=sum(r['direct'] is None for r in diffs),
                shorter=sum(i < 0 for i in deltas), longer=sum(i > 0 for i in deltas),
                gained=sum(max(0, i) for i in deltas), lost=sum(max(0, -i) for i in deltas),
                direct_gain=gain, direct_loss=loss, later=sum(deltas)-gain+loss)


def report(games, records, keys, roles):
    summary = {}
    rows = []
    for key in keys:
        group = games[key]
        scores = {k: group[k]['returns'] for k in roles}
        uid = group['original']['points'][0]['card']['id']
        rows.append(dict(panel=key[0], i=key[1], id=uid, scores=scores,
                         vs={k: compare(group['update'], group[k]) for k in roles if k != 'update'}))
    for k in roles:
        seq = [games[key][k] for key in keys]
        scores = [g['returns'] for g in seq]
        grades = [judge(g) for g in seq]
        info = [e for key in keys for e in records[key, k]['lessons']] if k != 'original' else []
        errors = [np.linalg.norm(np.subtract(e['target'], e['expected'])) for e in info]
        summary[k] = dict(total=sum(scores), median=float(np.median(scores)), zero=scores.count(0),
                          first=scores[0], first_six=sum(scores[:6]), scores=scores, motion=motion(seq),
                          offers=sum(g['offers'] for g in grades), partner=sum(g['partner'] for g in grades),
                          fallback=sum(g['fallback'] for g in grades), touched=sum(g['touch'] for g in grades),
                          faults=dict(Counter(g['fault'] for g in grades)), early=sum(e['early'] for e in info),
                          lessons=len(info), mean_error=float(np.mean(errors)) if errors else None)
    contrast = {k: summarize([r['vs'][k] for r in rows]) for k in roles if k != 'update'}
    old, new = summary['original'], summary['update']
    a, b = old['motion']['measured'], new['motion']['measured']
    advance = (new['median'] > old['median'] and
               all(contrast[r]['trimmed'] > 0 and new['zero'] <= summary[r]['zero'] for r in ('original', 'fixed'))
               and b['rapid_rate'] <= a['rapid_rate'] and b['jerk'] <= a['jerk'])
    return dict(n=len(keys), results=summary, contrasts=contrast, rows=rows, advance=advance)


def main():
    data, files = complete.load()
    assert all(digest(k) == v for k, v in data['pins'].items())
    games, records = integrate(data)
    comparisons = {}
    for name in ('all', *job.HISTORY, 'reset'):
        roles = (*BASE, 'reset') if name == 'reset' else BASE
        keys = [key for key, g in games.items() if set(roles) <= set(g)
                and (name in ('all', 'reset') or key[0] == name)]
        if keys:
            comparisons[name] = results = report(games, records, keys, roles)
            print(name, len(keys), results['contrasts'], results['advance'])
    times = np.array([x for g in data['branches'].values() for p in g['points'] for x in p.get('times', [])])/1e6
    out = dict(pins=screen.pins({*files, Path(__file__)}), comparisons=comparisons, blocked=data["blocked"], cutoff=data["cutoff"],
               unmatched=[str(k) for k, g in games.items() if 'fixed' not in g],
               timing=dict(n=len(times), ms=np.percentile(times, [50, 99, 100], axis=0).tolist(),
                           slow=(times > 1000/60).sum(axis=0).tolist()))
    with REPORT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(out['timing'], process_time())


if __name__ == '__main__':
    main()

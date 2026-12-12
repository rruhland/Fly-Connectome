"""Test whether delayed outcome credit could reject a harmful movement in practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1025_reply_credit as E
from .tt4_transfer_trial import _read, _write, _hash

B = E.B
ROOT = Path('artifacts/tt1026_delayed_filter')
SOURCES = E.ROOT / 'summary.json'


def practice(rows, delayed):
    """Only use matched TT969 practice. Never use target or family in a decision."""
    value = {1: 0, 2: 0}
    by_index = {r['i']: r for r in rows if 'issued' in r}
    events, policy = [], []
    for i in range(24):
        policy.append([a for a in value if value[a] >= 0])
        if i not in by_index:
            continue
        r = by_index[i]
        assert all(v['mismatch'] is None for v in r['issued'])
        act = r['issued'][1]['edit']['action']
        now = int(r['paid'][1]) - int(r['paid'][0])
        later = 0
        if r.get('common'):
            a, b = r['next']
            later = int(b['next_paid']) - int(a['next_paid'])
        value[act] += now + delayed * later
        events.append(dict(i=i, act=act, enabled=act in policy[-1], now=now, later=later,
                           common=r.get('common', []), value=value[act]))
    return dict(policy=policy, events=events, value=value)


def replay(m, state, g, rule):
    score, replies, commands = 0, 0, 0
    for j, pt in enumerate(g['points']):
        for k, w in enumerate(pt['windows']):
            r = E.issue(m, state, pt, k, rule)
            if r['mismatch'] is not None:
                return dict(score=score, replies=replies, commands=commands + r['mismatch'],
                            mismatch=[j, k, r['mismatch']])
            commands += r['commands']
            state = r['state']
            if pt['credit'][k]['legal']:
                score += 1
                replies += int(k+1 < len(pt['windows']))
    assert g['complete'] and score == g['returns'] and g['points'][-1]['reason'] == 'arm_fault'
    return dict(score=score, replies=replies, commands=commands, mismatch=None)


def bound(rows):
    lo = [v['score'] for v in rows]
    hi = [s if v['mismatch'] is None else np.inf for s, v in zip(lo, rows, strict=True)]
    top = float(np.median(hi))
    return dict(exact=sum(v['mismatch'] is None for v in rows),
                median=[float(np.median(lo)), top if np.isfinite(top) else None],
                floor=sum(lo), zero_possible=lo.count(0))


def run():
    ROOT.mkdir(exist_ok=True)
    t = process_time()
    plan = _read(B.PLAN)
    src = _read(SOURCES)
    assert src['source'] == _hash(Path(E.__file__))
    controls = {role: _read(B.ROOT/f'{role}.json') for role in B.ROLES}
    prior = practice(src['rows'], False)
    delayed = practice(src['rows'], True)
    policies = dict(now=prior['policy'], both=delayed['policy'], pitch=[[1]]*24)
    results = {key: [] for key in policies}
    with patch.object(B.G.H.U.R.G, 'Slow', B.G.H.Slow):
        m = B.motor('prior')
        for i in range(24):
            games = []
            for role, info in controls.items():
                f = B.ROOT/f'{role}-{i:02}.json.gz'
                assert info['files'][i] == _hash(f)
                games.append(_read(f))
            state = games[0]['start']
            cache = {}
            for key, history in policies.items():
                allowed = history[i]
                if tuple(allowed) not in cache:
                    rule = [x for x in plan['policy'] if x[-1] in allowed]
                    candidates = []
                    for g in games:
                        result = replay(m, state, g, rule)
                        candidates.append(dict(result, source=g['role']))
                        if result['mismatch'] is None:
                            break
                    cache[tuple(allowed)] = max(candidates, key=lambda v:
                        (v['mismatch'] is None, v['score'], v['commands']))
                results[key].append(cache[tuple(allowed)])
    counts = {k: bound(v) for k, v in results.items()}
    print(counts, process_time() - t)
    files = [SOURCES, B.PLAN, Path(__file__), *(B.ROOT/f'{v}.json' for v in B.ROLES)]
    _write(ROOT/'summary.json', dict(files={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files},
           now=prior, both=delayed, results=results, counts=counts, cpu=process_time()-t))


if __name__ == '__main__':
    run()

"""Does the relationship between the previous edit and next award recur on TT994?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np
from scipy.spatial import cKDTree

from . import tt1025_reply_credit as E, tt994_mixed_reflex as F
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1027_reply_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('prior', 'unusual')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(E.__file__), Path(F.__file__), E.ROOT/'summary.json',
             E.SUPPORT, E.SLOPE, F.PLAN, F.E.MODEL, F.Gate.CHECKPOINT]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='During TT994 collection, before inspecting any TT994 game results, '
        'fix prior vs unusual at their first differing command in each of 24 games. '
        'Require matched arrival, step 10, two legal returns and replies on the same point. '
        'Report all other cases. Assess the next awards, same selected target, and '
        'whether a single follow-up rule issues the actual active commands on both '
        'histories. Reconstruct both edits from the same pre-edit prior memory. '
        'Assess TT988 distance on the next camera cue at +6 and the TT854 slope on '
        'the previous observed flight. Tie missing cues. No training.',
        decision='Seek three or more discordant next awards with common next rule '
        'and unchanged target, positive net ordering for lower optical distance and '
        'greater net than TT854. If sparse or negative keep as descriptive evidence. '
        'No change to the live policy.'))


def reissue(m, state, pt, k, role):
    mem = F.Memory('carry', state)
    w = pt['windows'][k]
    m.mode, m.pre = role, w['pre']
    move = F.Select(m, mem)
    prev = np.array(w['pre'][-1]['q'])
    for j, r in enumerate(w['ticks']):
        q = np.array(r['q'])
        command = move.step(j, r['x'], q, prev, np.array(r['ref']), m.limits)
        if command.tolist() != pt['actions'][w['t']+j]:
            return None
        prev = q
    mem.update(move.choice, pt['credit'][k]['legal'])
    return mem.state()


def compare(m, state, pt, k, role):
    after = reissue(m, state, pt, k, role)
    if after is None:
        return []
    return [candidate for candidate in ROLES if reissue(m, after, pt, k+1, candidate) is not None]


def extract(tree, beta, pt, k):
    w, u = pt['windows'][k:k+2]
    req = pt['placements']['requested'][k+1]
    x = u['ticks'][6]['x'] if len(u['ticks']) > 6 else None
    z = E.flight.optical(w.get('outgoing', []))
    return dict(paid=pt['credit'][k+1]['legal'], sector=req.get('selected_sector', 'ordinary'),
                distance=None if E.view(x) is None else E.distance(tree, x),
                slope=None if z is None else float(z @ beta))


def rows(m):
    tree = cKDTree([r['6'][:6] for r in _read(E.SUPPORT)['base'] if '6' in r])
    beta = _read(E.SLOPE)['beta']
    sources = [F.read(role)[0] for role in ROLES]
    for i, pair in enumerate(zip(*sources, strict=True)):
        r = F.first(i, pair)
        if not r:
            yield dict(i=i, reason='unchanged')
            continue
        j, k = r['j'], r['k']
        pts = [g['points'][j] for g in pair]
        if not r['matched'] or r['step'] != 10:
            yield dict(r, reason='indirect')
        elif not all(r['paid']):
            yield dict(r, reason='immediate outcome')
        elif min(len(pt['windows']) for pt in pts) <= k+1:
            yield dict(r, reason='no reply')
        else:
            mem = F.Memory('carry', pair[0]['start'])
            for n, pt in enumerate(pair[0]['points'][:j+1]):
                for c in pt['credit'][:k if n == j else None]:
                    mem.update(c['eligibility'], c['legal'])
            req = [pt['placements']['requested'][k+1] for pt in pts]
            assert req[0]['target'] == req[1]['target']
            rules = [compare(m, mem.state(), pt, k, role) for pt, role in zip(pts, ROLES, strict=True)]
            common = sorted(set(rules[0]) & set(rules[1]))
            yield dict(r, reason='paired', same=req[0].get('selected_target') == req[1].get('selected_target'),
                       common=common, next=[extract(tree, beta, pt, k) for pt in pts])


def stats(group):
    def rank(a, b, key):
        if a[key] is None or b[key] is None:
            return 0
        return int(np.sign(b[key] - a[key])) * (1 if key == 'slope' else -1)
    pairs = [r['next'] for r in group]
    outcomes = [int(b['paid']) - int(a['paid']) for a, b in pairs]
    wins, losses = outcomes.count(1), outcomes.count(-1)
    net = {key: sum(y * rank(a, b, key) for y, (a, b) in zip(outcomes, pairs, strict=True))
           for key in ('distance', 'slope')}
    return dict(n=len(group), wins=wins, losses=losses, discordant=wins+losses, net=net)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    files = [F.ROOT/f'{role}.json' for role in ROLES]
    assert all(f.exists() for f in files)
    t = process_time()
    with patch.object(F.G.H.U.R.G, 'Slow', F.G.H.Slow):
        data = list(rows(F.motor('prior')))
    assert len(data) == 24
    paired = [r for r in data if r['reason'] == 'paired']
    groups = dict(all=paired, same=[r for r in paired if r['same']],
                  switched=[r for r in paired if not r['same']],
                  same_common=[r for r in paired if r['same'] and r['common']])
    report = {name: stats(v) for name, v in groups.items()}
    s = report['same_common']
    evidence = s['discordant'] >= 3 and s['net']['distance'] > max(0, s['net']['slope'])
    print(report, evidence)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), files={str(f): _hash(f) for f in files},
           rows=data, report=report, evidence=evidence, cpu=process_time()-t))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()

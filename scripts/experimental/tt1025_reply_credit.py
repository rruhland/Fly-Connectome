"""Two-shot attribution at the first command difference in historical mixed games."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt969_mixed_offset as B, tt852_reply_memory as flight
from .so101_phase import SCALE
from .tt830_low_sighting import view
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1025_reply_credit')
DECK = (
    ('934_early_games', 'paired', 'early'),
    ('958_live_edits', '../tt957_mixed_practice/early', 'edit'),
    ('969_mixed_offset', 'prior', 'offset'),
    ('976_phase_learning', '../tt969_mixed_offset/prior', 'phase'),
)
SUPPORT = ROOT.parent / 'tt988_public_support/observations.json.gz'
SLOPE = ROOT.parent / 'tt854_flight_effect/summary.json'


def distance(tree, x):
    return float(tree.query(view(x) / SCALE[:6], k=5)[0][-1])


def readout(tree, beta, pt, k):
    w, u = pt['windows'][k:k+2]
    x = u['ticks'][6]['x']
    out = flight.optical(w['outgoing'])
    last = [r for _, r in w['outgoing'] if r[4] > .85 and r[1] > 0][-1]
    # Only audit uses partner labels. They do not enter any score.
    req = pt['placements']['requested'][k+1]
    return dict(next_paid=pt['credit'][k+1]['legal'], sector=req.get('selected_sector', 'ordinary'),
                distance=distance(tree, x), cue=view(x).tolist(), depth=float(out[0] * .24),
                placement=last[1] - abs(last[0]), slope=float(out @ beta))


def before(g, j, k):
    mem = B.G.Memory('carry', g['start'])
    for n, pt in enumerate(g['points'][:j+1]):
        for c in pt['credit'][:k if n == j else None]:
            mem.update(c['eligibility'], c['legal'])
    return mem.state()


def issue(m, state, pt, k, policy):
    """Run the controller on logged observations. Stop at the first mismatched command."""
    w = pt['windows'][k]
    m.pre, m.credit = w['pre'], policy
    mem = B.G.Memory('carry', state)
    move = B.Select(m, mem)
    prev = np.array(w['pre'][-1]['q'])
    edit = None
    z = None
    for j, r in enumerate(w['ticks']):
        q, ref = np.array(r['q']), np.array(r['ref'])
        u = move.step(j, r['x'], q, prev, ref, m.limits)
        if u.tolist() != pt['actions'][w['t']+j]:
            return dict(mismatch=j)
        if j == 10:
            edit = getattr(move, 'edit', None)
            if r['x'] is not None and not move.slow and not (move.choice or {}).get('early'):
                d = move.block if move.route and move.route['use'] else move.d[10:]
                if len(d) == 10:
                    _, _, path = m.predict(r['x'], q, prev, ref, d)
                    z = B.V.K.strike(np.array([r['x']]), m.mapper.predict(path)[None])[0].tolist()
        prev = q
    mem.update(move.choice, pt['credit'][k]['legal'])
    return dict(mismatch=None, commands=len(w['ticks']), edit=edit, z=z, state=mem.state())


def audit(m, state, pt, k, policy, follow):
    r = issue(m, state, pt, k, policy)
    after = r.pop('state', None)
    if follow and after is not None:
        r['next'] = {role: issue(m, after, pt, k+1, rule)['mismatch']
                     for role, rule in zip(B.ROLES, ([], _read(B.PLAN)['policy']), strict=True)}
    return r


def collect(m, files):
    def load(f):
        files[str(f)] = _hash(f)
        return _read(f)

    tree = cKDTree([r['6'][:6] for r in load(SUPPORT)['base'] if '6' in r])
    beta = load(SLOPE)['beta']
    policy = load(B.PLAN)['policy']
    for panel, a, b in DECK:
        root = ROOT.parent / ('tt' + panel)
        for change in load(root/'summary.json')['changes']:
            i, j, k = (change[s] for s in 'ijk')
            games = [load((root / f'{name}-{i:02}.json.gz').resolve().relative_to(Path.cwd()))
                     for name in (a, b)]
            pa, pb = pts = [g['points'][j] for g in games]
            assert pa['card'] == pb['card'] and pa['shot'] == pb['shot']
            t = next(n for n, (x, y) in enumerate(zip(pa['actions'], pb['actions'])) if x != y)
            assert all(p['actions'] == q['actions'] for p, q in
                       zip(games[0]['points'][:j], games[1]['points'][:j], strict=True))
            assert all(p['windows'][k]['t'] + len(p['windows'][k]['ticks']) > t for p in pts)
            both = min(len(p['windows']) for p in pts) > k+1
            row = dict(panel=panel[:3], i=i, j=j, k=k, step=t-pa['windows'][k]['t'],
                       launch=pa['card']['id'], paid=[p['credit'][k]['legal'] for p in pts])
            if both:
                assert all(row['paid'])
                targets = [p['placements']['requested'][k+1] for p in pts]
                assert targets[0]['target'] == targets[1]['target']
                row['next'] = [readout(tree, beta, p, k) for p in pts]
                row['same'] = targets[0].get('selected_target') == targets[1].get('selected_target')
            if panel.startswith('969') and row['step'] == 10:
                state = before(games[0], j, k)
                row['issued'] = [audit(m, state, p, k, rule, both)
                                 for p, rule in zip(pts, ([], policy), strict=True)]
                if both:
                    row['common'] = [role for role in B.ROLES if all(
                        'next' in r and r['next'][role] is None for r in row['issued'])]
            yield row


def compare(rows):
    comparable = [(a, b) for r in rows for a, b in [r['next']] if a['next_paid'] != b['next_paid']]
    def net(key):
        sign = -1 if key == 'distance' else 1
        return sum(int(sign * np.sign(a[key] - b[key])) * (a['next_paid'] - b['next_paid'])
                   for a, b in comparable)
    return dict(n=len(rows), discordant=len(comparable),
                net={key: net(key) for key in ('depth', 'placement', 'slope', 'distance')})


def run():
    t = process_time()
    ROOT.mkdir(exist_ok=True)
    files = {}
    with patch.object(B.G.H.U.R.G, 'Slow', B.G.H.Slow):
        rows = list(collect(B.motor('prior'), files))
    pairs = [r for r in rows if 'next' in r]
    groups = dict(all=pairs, same=[r for r in pairs if r['same']],
                  switched=[r for r in pairs if not r['same']],
                  same_common=[r for r in pairs if r['same'] and r.get('common')])
    counts = {k: compare(v) for k, v in groups.items()}
    print(counts, process_time() - t)
    _write(ROOT/'summary.json', dict(files=files, source=_hash(Path(__file__)),
           counts=counts, rows=rows, cpu=process_time() - t))


if __name__ == '__main__':
    run()

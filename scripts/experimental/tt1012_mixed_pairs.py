"""Frozen TT1011 on two TT957 archives. No native trial calls."""
from pathlib import Path
import sys
import numpy as np

from . import tt1011_opposite_credit as P
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1012_mixed_pairs')
PLAN = ROOT / 'protocol.json'
SHIFT = Path('artifacts/tt992_target_space')
SPEED = Path('artifacts/tt1000_velocity_practice')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd()), P.PLAN]
    for path in (SHIFT, SPEED):
        files.extend([path / 'protocol.json', path / 'summary.json'])
    _write(PLAN, dict(
        pins={str(f): _hash(f) for f in files},
        method='Freeze TT1011 decisions and tests. Separate TT957 panels '
        'of games 0-11 teaching games 12-23. Exclude baseline disagreement. '
        'TT992 uses the +6 public projection. TT1000 uses predicted lateral '
        'and vertical offsets and three departure components under the '
        'original movement at +10, scaled by the TT1000 units. No teacher '
        'approach or outcome in the input. These are reused games, including '
        'approaches already examined for low and pitch actions. TT992 '
        'aggregate results known and below their action coverage threshold. '
        'Record whether TT1011 low reproduces TT959. Quantify how many '
        'opposite pairs are informative and how often the practice readout '
        'changes its chosen action versus frozen. Do not aggregate across '
        'the overlapping panels. No live or independent evidence.'))


def velocity():
    p, s = [_read(SPEED / name) for name in ('protocol.json', 'summary.json')]
    assert _hash(SPEED / 'protocol.json') == s['protocol']
    actions = np.vstack([np.eye(5), -np.eye(5)])
    rows = []
    for i,(game,h) in enumerate(zip(p['games'], s['files'], strict=True)):
        f = SPEED / f'game-{i:02}.json.gz'
        assert _hash(f) == h and _hash(Path(game)) == p['pins'][game]
        archive = _read(f)
        assert archive['protocol'] == s['protocol']
        points = _read(Path(game))['points']
        for row in archive['rows']:
            packet = row['packet']
            np.testing.assert_array_equal(row['coeff'][1:], actions)
            base, *y = row['legal']
            pt = points[row['j']]
            assert pt['credit'][row['k']]['legal'] == row['paid']
            if row['paid'] != base:
                continue
            x = np.array([packet['rel'][0], packet['rel'][2], *packet['z'][18:21]])
            x /= [.027, .027, .55, .55, .55]
            rows.append(P.Row(i, pt['card']['id'], x, base, np.array(y, int)))
    assert len(rows) == s['agree']
    return actions, rows


def diagnostic(acts, rows, result):
    learner = P.Learner(acts, 'carry')
    paths = result['paths']
    a, b = paths['carry'], paths['frozen']
    informative = [r.y[learner.axes] != r.y[learner.opposite[learner.axes]] for r in rows]
    return dict(available=int(np.size(informative)), informative=int(np.sum(informative)),
                paid_probes=len(a)*2, observed=sum(x['first'] != x['second'] for x in a),
                changed=sum(x['a'] != y['a'] for x, y in zip(a,b,strict=True)),
                first_gains=sum(x['first'] > y['first'] and not x['base']
                                for x,y in zip(a,b,strict=True)),
                first_losses=sum(x['first'] < y['first'] and not x['base']
                                 for x,y in zip(a,b,strict=True)))


def run():
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    assert all(_hash(Path(f)) == h for f,h in _read(P.PLAN)['pins'].items())
    results, details = {}, {}
    for name, acts, train, test in P.historical():
        r = P.score(acts, train, test)
        assert r == _read(P.ROOT / 'summary.json')['result'][name]
        details[name] = diagnostic(acts, test, r)
        if name == 'low':
            z = _read(Path('artifacts/tt959_low_feedback/fit.json.gz'))['z']
            details[name]['same_as_tt959'] = sum(t['use'] and np.array_equal(acts[t['a']], np.ravel(z))
                                                  for t in r['paths']['carry'])
    for name, (acts, rows) in [('shift', P.shifts(SHIFT)), ('speed', velocity())]:
        train = [r for r in rows if r.game < 12]
        test = [r for r in rows if r.game >= 12]
        r = P.score(acts, train, test)
        results[name] = r
        details[name] = diagnostic(acts, test, r)
        print(name, r['misses'], r['possible'], r['random'], r['stats'])
    print(details)
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), result=results, details=details))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()

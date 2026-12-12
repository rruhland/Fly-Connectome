"""Passive audit of public TT994 eligibility and selected-action credit."""
from pathlib import Path
import sys
import numpy as np

from . import tt1014_gate as Gate
from .tt4_transfer_trial import _read, _write, _hash


ROOT = Path('artifacts/tt1014_live_credit')
PLAN = ROOT / 'protocol.json'
SRC = Path('artifacts/tt994_mixed_reflex')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd()), SRC/'protocol.json',
             Gate.PLAN, Gate.CHECKPOINT, Gate.R.PLAN]
    _write(PLAN, dict(pins={str(f):_hash(f) for f in files},
        method='Post-enrollment TT994 audit. Public reconstruction of all '
        'left-specialist uses at +10 to check whether a transient eligibility '
        'could be lost when the following step rebuilds the choice. '
        'Verify each actual risk update and compare passive alternatives '
        'using exactly the same executed observations and outcomes. '
        'Matched results require an alternative actually executed on '
        'TT994 prior or unusual with identical point prefix, observation '
        'and correction. No simulated grades. Limited logs checked before '
        'design. No changes to TT994.'))


def left_check(X, motor, mem, pt, k):
    w = pt['windows'][k]
    motor.pre = w['pre']
    move = X.Select(motor, mem)
    prev = np.array(w['pre'][-1]['q'])
    for j, obs in enumerate(w['ticks'][:11]):
        q = np.asarray(obs['q'])
        u = move.step(j, obs['x'], q, prev, np.array(obs['ref']), motor.limits)
        np.testing.assert_array_equal(u, pt['actions'][w['t']+j])
        prev = q
    assert move.route['use'] and move.block.shape == (14, 5)
    assert 'reflex' not in move.choice
    return len(w['ticks']) >= 11


def counterpart(g, point, j, k, note):
    if j >= len(g['points']):
        return None
    other = g['points'][j]
    if point['card'] != other['card'] or point['shot'] != other['shot'] or k >= len(other['credit']):
        return None
    a,b = point['windows'][k], other['windows'][k]
    t = a['t']+10
    if (a['t'] != b['t'] or point['actions'][:t] != other['actions'][:t] or
            a['ticks'][:11] != b['ticks'][:11] or point['actions'][t] == other['actions'][t]):
        return None
    credit = other['credit'][k]
    alt = (credit['eligibility'] or {}).get('reflex')
    if (not alt or alt['feature'] != note['feature'] or alt['coeff'] != note['coeff']
            or alt['action'] == note['action']):
        return None
    return int(credit['legal'])


def replay(X):
    plan = _read(SRC/'protocol.json')
    assert all(_hash(Path(f)) == h for f,h in plan['pins'].items())
    roles = plan['roles']
    summaries = {k:_read(SRC/f'{k}.json') for k in roles}
    motors = {k:X.motor(k) for k in roles}
    left = {k:[] for k in roles}
    gate = Gate.load()
    passive = dict(frozen=Gate.load(), wins=Gate.load(), errors=Gate.load(),
                   trained=Gate.load('trained'), empty=Gate.R.Risk())
    trials = []
    states = {k:plan['start'] for k in roles}
    for i in plan['indices']:
        games = {}
        for role in roles:
            f = SRC/f'{role}-{i:02}.json.gz'
            assert _hash(f) == summaries[role]['files'][i]
            g = games[role] = _read(f)
            assert g['protocol'] == _hash(SRC/'protocol.json') and g['start'] == states[role]
            mem = X.Memory('carry', g['start'])
            for j,pt in enumerate(g['points']):
                for k,c in enumerate(pt['credit']):
                    e = c['eligibility'] or {}
                    if (e.get('route') or {}).get('use'):
                        hit = left_check(X, motors[role], mem, pt, k)
                        assert 'reflex' not in e
                        left[role].append(dict(i=i,j=j,k=k,reached=hit))
                    mem.update(e, c['legal'])
            assert mem.state() == g['end']
            states[role] = g['end']
        risk = games['risk']
        assert Gate.state(gate) == risk['start']['risk']
        for j,pt in enumerate(risk['points']):
            for k,c in enumerate(pt['credit']):
                note = (c['eligibility'] or {}).get('reflex')
                if not note:
                    continue
                x = np.array(note['feature'])
                offered = note['offered']
                a = int(gate.choose(x, offered))
                assert a == note['action']
                paid = int(c['legal'])
                disagree = [name for name,v in passive.items() if v.choose(x, offered) != a]
                observed = {role:counterpart(games[role],pt,j,k,note)
                            for role in roles if role != 'risk'} if disagree else {}
                other = {v for v in observed.values() if v is not None}
                assert len(other) <= 1
                trials.append(dict(i=i,j=j,k=k,offered=offered,action=a,paid=paid,disagree=disagree,
                                   alternative=next(iter(other),None)))
                gate.observe(x, a, 1-paid)
                for name in ('empty', 'trained', 'wins' if paid else 'errors'):
                    passive[name].observe(x, a, 1-paid)
        assert Gate.state(gate) == risk['end']['risk']
    stats = {}
    for name in passive:
        changes = [r for r in trials if name in r['disagree']]
        d = [r['paid']-r['alternative'] for r in changes if r['alternative'] is not None]
        stats[name] = dict(changes=len(changes), matched=len(d), gained=d.count(1), lost=d.count(-1))
    return dict(protocol=_hash(PLAN), summaries={k:_hash(SRC/f'{k}.json') for k in roles},
                left=left, trials=trials, n=len(trials), offered=sum(r['offered'] for r in trials),
                edits=sum(r['action'] for r in trials), stats=stats)


def run():
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    from . import tt994_mixed_reflex as X
    result = replay(X)
    print({k:len(t) for k,t in result['left'].items()}, result['n'], result['stats'])
    _write(ROOT/'summary.json', result)


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()

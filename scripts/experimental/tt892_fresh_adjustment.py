"""Preassigned TT888 continual replay with original TT872 player retained as a control."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
from . import tt889_transfer_games as P, tt872_audit as A, tt872_witness as W
from .tt4_transfer_trial import _read,_write,_hash

E,Q = P.E,P.Q
J = E.J
ROOT = Path('artifacts/tt892_fresh_adjustment')
PLAN = ROOT/'protocol.json'
SEED = 892121226
N = 24
LAST = E.path('carry',23)
ROLES = ('carry','locked','cold','reset','previous','stock')
oldmotor = E.motor
verify_original = E.verify


def design():
    assert _read(P.ROOT/'summary.json')['advance']
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(E.ROOT/'summary.json')
    assert s['results']['carry']['files'][-1]==_hash(LAST)
    start = _read(LAST)['end']
    assert start['n']==[172,5638] and len(start['lessons'])==187
    with patch.multiple(J,ROOT=ROOT,PLAN=PLAN,SEED=SEED,N=N):
        deck,count = J.allocate()
    ids = [r['id'] for r in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    for d in _read(E.D.PLAN)['decks']+_read(E.X.PLAN)['decks']+[_read(E.PLAN)['deck']]:
        assert not set(deck['fingerprints'].values()).intersection(d['fingerprints'].values())
    assert all(c['exposure']==('compact' if i%2==0 else 'lateral') for i,c in enumerate(deck['assessment']))
    files = [Path(__file__),Path(A.__file__),Path(W.__file__),Path(E.__file__),Path(P.__file__),
             P.PLAN,P.ROOT/'summary.json',P.ROOT/'pilot.json',LAST,E.PLAN,E.ROOT/'summary.json',
             Q.PLAN,Q.ROOT/'summary.json',P.B.PLAN,P.B.ROOT/'summary.json',P.K.PLAN,Q.PRIOR]
    pins = {}
    for f in (E.PLAN,Q.PLAN,P.PLAN):
        pins.update(_read(f)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(k))==h for k,h in pins.items())
    _write(PLAN,dict(seed=SEED,deck=deck,allocator_files=count,start=start,roles=ROLES,
        rule=_read(Q.PRIOR)['rule'],pins=pins,
        method='New measured allocator starts on TT478, alternating compact '
        'and lateral. TT872 carry endpoint with TT886 fitted preferences '
        'in TT888 direct motor. Active timing and competence learning. '
        'No TT889 updates. Play all primary starts live in order until '
        'actual arm fault. Opponent misses preserve count, serves unpaid. '
        'Training-only matched interventions disabled. Track reach separately.',
        controls='Lock timing and competence, learn both from empty, reset '
        'both each game, previous TT872 without adjustment from identical '
        'start, stock TT553. Never reuse a primary or stock game to replace '
        'primary or stock play. Other controls may replay exact active '
        'commands with identical activation and their own learning trace.',
        gate='Primary median >=30 and <=1 immediate. Report answers against '
        '99% goal, physical workspace, comparison and evidence for earlier '
        'experience. Require larger independent confirmation. Replay a '
        'primary 100 with CAD and state verification when available.'))
    print(count,_hash(PLAN))


def motor(role):
    if role=='previous':
        return oldmotor('carry')
    return Q.Motor(_read(PLAN)['rule'])


def verify(g,m,mem,live):
    if not live:
        source = g.get('role')
        if bool(source=='previous')!=bool(not isinstance(m,Q.Motor)):
            if any((c['eligibility'] or {}).get('adjust') for pt in g['points'] for c in pt['credit']):
                return None
    return verify_original(g,m,mem,live)


@contextmanager
def context():
    with (patch.multiple(E,ROOT=ROOT,PLAN=PLAN,SEED=SEED,N=N,ROLES=ROLES,motor=motor,verify=verify),
          patch.object(A,'ROOT',ROOT),patch.object(E.D,'LAST',LAST)):
        yield


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with context():
            if cmd=='audit':
                A.run(sys.argv[2],int(sys.argv[3]),'follow' in sys.argv)
            elif cmd=='witness':
                with E.context('carry'):
                    W.run(int(sys.argv[2]))
            elif cmd=='report':
                A.report()
            else:
                E.run(cmd,int(sys.argv[2]),'follow' in sys.argv)

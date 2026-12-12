"""Set aside new right-side practice assignments for a matched skill test."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt893_right_coach as C
from .tt4_transfer_trial import _read,_write,_hash

R,M,W = C.R,C.R.M,C.W
ROOT = Path('artifacts/tt894_right_course')
PLAN = ROOT/'protocol.json'
Base = W.Wing


class Bank(Base):
    def __init__(self,m):
        with patch.object(W,'C',C):
            super().__init__(m)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(C.ROOT/'summary.json')['advance']
    old = Path('artifacts/tt775_online_clock/protocol.json')
    deck = _read(old)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][12:24]]
    p = _read(R.PLAN)
    assert not {z['card']['id'] for z in cases}&{z['card']['id'] for z in p['cases']}
    files = [Path(m.__file__) for m in (C,R,M,W,R.T,R.A,R.T.X.M,M.J,M.J.C)]
    files += [Path(__file__),C.PLAN,R.PLAN,old,C.ROOT/'summary.json',R.ROOT/'summary.json']
    for i,v in enumerate(_read(C.ROOT/'summary.json')['files']):
        assert _hash(C.path(i))==v
        files.append(C.path(i))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cases=cases,roles=['trio'],lessons=[],
        design='Second twelve TT775 starts. Single historical points, '
        'TT817 practice opponent with right requests each earned reply. '
        'No TT893 launch overlap. As in TT874 start with TT861 clock, '
        'learn timing using TT848 motor. Force prior rather than new '
        'right skill on every approach. Check native shots and reproduce '
        'all motor outputs. Use as a test course for later interventions. '
        'No influence on TT892. No fresh or complete streak claim.',
        gate='If at least four missed right approaches on >=12 right cues '
        'and >=98% replies then compare TT893 movement on all such '
        'approaches including paid controls. Otherwise stop.')
    _write(PLAN,p)


def report():
    p = M.check()
    m = R.T.X.M.Motor()
    m.wing = Bank(m)
    with M.context():
        s,points = R.A.audit('trio',p,m)
    s['right'] = s.pop('left')
    s['paid'] = s.pop('left_paid')
    s['advance'] = s['right']>=12 and s['right']-s['paid']>=4 and s['coverage']['reply_rate']>=.98
    print(s['total'],s['paid'],s['right'],s['coverage']['reply_rate'],s['advance'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),**s))


if __name__=='__main__':
    cmd = sys.argv[1]
    with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=['trio'],Memory=R.T.U.Memory),
          patch.object(M.J.D,'Motor',R.T.X.M.Motor),patch.object(W.L,'family',R.family),
          patch.multiple(W,cue=R.right,Wing=Bank)):
        if cmd=='run':
            worker = M.S.C.worker
            with patch.object(M.S.C,'worker',lambda _:worker([2])):
                M.run('trio')
                report()
        else:
            globals()[cmd]()

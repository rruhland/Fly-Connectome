"""Test the contribution of optical rebound learning after the first hit."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1320_soft_rebound as S
from .tt4_transfer_trial import _hash, _read, _write

C,A = S.C,S.A
F = A.sensor.shared.face
ROOT = Path('artifacts/tt1321_rebound_only')
PLAN = ROOT/'protocol.json'


class Rebound(F.Face):
    """Update e only. Keep the gravity and aim bias estimates at table values."""
    def __init__(self,limits,center,rise):
        super().__init__(limits,center,rise,'frozen')

    def adapt(self):
        bias = self.bias.copy()
        self.online = True
        try:
            super().adapt()
        finally:
            self.online = False
            self.bias = bias


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(S.PLAN)
    files = [Path(__file__),S.PLAN,S.ROOT/'summary.json',Path(S.__file__),Path(F.__file__),
             Path(F.J.D.M.__file__),Path(F.J.D.__file__),Path(F.J.D.M.T.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seeds=list(range(1321121201,1321121205)),
             method='TT1320 players sometimes adapted gravity before launch. '
             'Test the rebound coefficient alone using the same soft physics '
             'with four new matched wrist releases. Carry enables only the '
             'online optical rebound estimate. No change to frozen. TT1298 '
             'matched launch checks, first 15 rises, compare with frozen. '
             'Use the original accuracy and survival threshold. No nominal arm.')
    _write(PLAN,p)


def run(index,slot):
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN),patch.object(A,'PHYSICS',S.SOFT),patch.object(F,'Face',Rebound):
        C.run(index,slot)


def report():
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN):
        out = C.compare(ROOT)
    for i,row in enumerate(out['pairs']):
        z = _read(ROOT/str(i)/'wrist-carry.json.gz')
        a,b = [z[k]['bounce'] for k in ('before','after')]
        assert a['bias']==b['bias'] and a['g']==b['g']
        row.update(updates=b['trials'],initial_e=a['e'],final_e=b['e'])
    _write(ROOT/'summary.json',out)
    print(out['average_mm'],out['matched'],out['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

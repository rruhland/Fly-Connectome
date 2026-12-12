"""Prepare from the last public outbound track before a brief loss of sight."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1396_marked_block as F, tt1410_short_preparation as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1425_visual_ready')
PLAN = ROOT/'protocol.json'
Y = F.H.T.Y


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(F.PLAN)
    files = [Path(__file__),Path(Y.__file__),Path(P.__file__),F.PLAN,F.ROOT/'fixed.json',
             P.PLAN,P.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=['fixed'],method='TT1396 same eight historical assignments. After a '
        'slow outgoing track at the far side goes missing, anticipate the next '
        'approach with three controls of TT1410 preparation. Apply before knowing '
        'the incoming direction. No use of opponent timing, future camera or '
        'outcome. Ordinary player resumes after the three controls. Record every '
        'intervention in the preceding stroke. TT1410 and the four short public '
        'histories informed this exploratory choice. No sweep on failure.',
        gate='Seek at least one rescued follow-up, higher total, no added zeros, '
        'no loss of an earlier win on a matched first change and >=99% replies.')
    _write(PLAN,p)


def cue(x,y):
    return x is not None and y is None and x[1]>=.65 and 1.<x[4]<=2.3


class Ready(Y.Player):
    remaining = 0

    def command(self,x,q,ref,stride,lo,hi):
        old = self.history[-1]['x'] if self.history else None
        u = super().command(x,q,ref,stride,lo,hi)
        if not self.windows or self.active is not None and not self.active['expired']:
            self.remaining = 0
            return u
        w = self.windows[-1]
        if cue(old,x) and 'anticipate' not in w:
            w['anticipate'] = dict(start=self.tick-1,last=old,now=None,prior=[])
            self.remaining = 3
        if self.remaining:
            w['anticipate']['prior'].append(u.tolist())
            u = u.copy()
            u[0],u[3] = .8,-.8
            self.remaining -= 1
        return u


def run(slot):
    with patch.object(Y,'Player',Ready),patch.multiple(F,ROOT=ROOT,PLAN=PLAN):
        F.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

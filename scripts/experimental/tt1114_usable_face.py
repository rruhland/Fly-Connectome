"""Use the arm model to aim halfway between the handle exclusion and outer edge."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1113_common_pair as P
from .tt4_transfer_trial import _read,_write,_hash

J,R = P.J,P.R
ROOT = Path('artifacts/tt1114_usable_face')
PLAN = ROOT/'protocol.json'


def offset(radius=.076,handle=.0085,extension=.098-.043,ball=.02,face=.006):
    # At a flat contact the ball center is ball+face above the handle axis.
    margin = np.sqrt(max(0.,(ball+handle)**2-(ball+face)**2))
    return .5*(radius-extension+margin)


class Face(J.D.Damped):
    def step(self,x,q,ref):
        # Estimate displacement from the original level pose using the
        # fitted table tennis arm. Reuse the same home when the arm moves.
        if self.start is None:
            self.home = self.arm.pose(q)[0][1]
        depth = self.center[1]
        self.center[1] = depth+offset()+self.arm.pose(q)[0][1]-self.home
        try:
            return super().step(x,q,ref)
        finally:
            self.center[1] = depth


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(P.PLAN)
    files = [Path(__file__),Path(P.__file__),P.PLAN,P.ROOT/'summary.json']
    failures = []
    for cohort in (R,P):
        for r in _read(cohort.ROOT/'summary.json')['rows']:
            if r['role']=='long' and not r['censored']:
                f = cohort.ROOT/f"{r['profile']}-long-{r['i']}.json.gz"
                assert r['digest']==_hash(f)
                failures.append(_read(f)['trial']['events'][-1].get('collider'))
                files.append(f)
    assert failures==['learner_handle']*11
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(profiles=['worn'],seeds=p['seeds'][:2],roles=['long'],offset=offset(),
        method='Four historical failures from TT1111 and TT1113. Keep the '
        'TT1110 long calibration and TT1095 learner. Use known paddle and '
        'ball dimensions and the learned local encoder map to aim at the '
        'center of usable depth during level contact, relative to home. '
        'No change to the court, referee, initial state or sensing.',
        gate='Require three of four survivals through 420 commands, at least '
        'one per view. Stop this intervention otherwise.')
    _write(PLAN,p)


def run(view):
    assert view in ('wrist','hybrid')
    root = ROOT/view
    root.mkdir(exist_ok=True)
    with (patch.multiple(J,ROOT=root,PLAN=PLAN,ROLES=('long',)),
          patch.multiple(P,ROOT=root,PLAN=PLAN),patch.object(J.D,'Damped',Face)):
        if view=='wrist':
            J.run('worn')
        else:
            P.run('worn',1)
        P.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

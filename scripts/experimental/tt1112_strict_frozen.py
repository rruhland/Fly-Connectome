"""Replace only the TT1094 comparison that used a transient gravity fit."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1094_sparse_controls as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1112_strict_frozen')
PLAN = ROOT/'protocol.json'


class Fixed(C.Synced):
    """Keep all field estimates constant even during the sixth camera sample."""
    @property
    def g(self):
        return self.gravity

    @g.setter
    def g(self,value):
        if not hasattr(self,'gravity'):
            self.gravity = value


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    files = [Path(__file__),Path(C.__file__),C.PLAN,C.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=['frozen'],method='The previous frozen controller restored '
        'gravity at the end of each update. The sixth observation could '
        'still change the predicted return time inside that step. '
        'Prohibit even a transient change and reuse all eight releases. '
        'Same scoring code and clearance checks. No changes to the '
        'deployed learner, earlier artifacts or comparison group.',
        gate='Report all effects and reevaluate the TT1094 survival gate.')
    _write(PLAN,p)


def run(profile):
    p = _read(PLAN)
    assert profile in p['profiles'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    with C.G.longer_neck():
        w = C.V.WristWorld(view='wrist',physics=C.A.asdict(C.P.PROFILES[profile]))
        guard = C.G.audit.audit_cad()
    try:
        for i,seed in enumerate(p['seeds']):
            f = ROOT/f'{profile}-frozen-{i}.json.gz'
            if not f.exists():
                m = Fixed(w.limits,C.W.CENTER,C.W.RISE,'frozen')
                z = C.A.episode(w,m,p,seed,'stamped')
                assert z['before']==z['after']
                _write(f,dict(z,profile=profile,role='frozen',protocol=_hash(PLAN)))
            z = _read(f)
            print(profile,i,z['trial']['score'],z['censored'],flush=True)
            with patch.object(C.A,'ROOT',ROOT):
                C.A.audit(f,guard)
    finally:
        w.close()


def report():
    with patch.multiple(C.A,ROOT=ROOT,PLAN=PLAN):
        C.A.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

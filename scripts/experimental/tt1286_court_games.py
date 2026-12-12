"""Full native paired assessment of TT1285's actual changes on TT1186."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1189_early_games as B, tt1285_court as S
from .tt4_transfer_trial import _read,_write,_hash

N,W = B.N,B.W
ROOT = Path('artifacts/tt1286_court_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(m.__file__) for m in (S,S.low,S.low.pressure,S.low.wings,S.low.wings.guard,B)]
    files += [B.PLAN,B.ROOT/'summary.json',Path(__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Historical TT1186 openings and initial learner, TT1285 far opponent '
        'only. Actual outcomes through arm failure carrying online state. '
        'All original TT1186 gates and replay checks. Guard static clamp. '
        'Measure high >=1.25 m and wide absolute x >=.40 m contacts and '
        'timed patches. Aim for at least one of each, both wings, low <.95m and deep y< -1.60m actual opportunities, fast drives, and multiple changes on >=60% of all earned replies. '
        'Assess actual post-bounce reaction times. Report partial evidence '
        'and all coverage gaps. No human equivalence or qualification claim.')
    _write(PLAN,p)


def execute(stage,*args):
    with patch.multiple(N,ROOT=ROOT,PLAN=PLAN,S=S):
        if stage=='witness':
            with patch.object(W,'ROOT',ROOT):
                W.run('switch')
        else:
            getattr(N,stage)(*args)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        execute(*sys.argv[1:])

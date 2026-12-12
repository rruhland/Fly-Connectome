"""Sensitivity to a higher assumed rebound instead of the 0.5 control."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1901_wrist_audit as audit
from .tt4_transfer_trial import _read,_write,_hash

T = audit.T
ROOT = Path('artifacts/tt1902_round_rebound')
PLAN = ROOT/'protocol.json'
ARMS = dict(fitted=(1,1,1),cold_high=(0,0,1),rough=(1,0,1))
actor,body = T.actor,T.body


def design():
    ROOT.mkdir()
    p = T.check()
    for f in (T.PLAN,Path(__file__)):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(arms=ARMS,transfer=.8,method='Post hoc sensitivity after early TT1900 outcomes. '
             'Round the known table estimate to one decimal, fixing 0.8 as a high '
             'assumed rebound. No bounce fit. Use full, cold and camera-only '
             'controls on the same TT1900 releases. Descriptive '
             'only. This favorable assumption is informed by the learned value.')
    _write(PLAN,p)


def check():
    p = _read(PLAN)
    base = T.check()
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert all(p[k]==base[k] for k in ('jobs','physics','target','cap'))
    assert p['arms']=={k:list(v) for k,v in ARMS.items()}
    assert p['transfer']==round(base['transfer'],1)
    return p


def run(slot):
    p = check()
    with patch.multiple(T,ARMS=ARMS,ROOT=ROOT,PLAN=PLAN,check=lambda:p):
        T.run(slot)


def report():
    result = audit.analyze(sys.modules[__name__])
    _write(ROOT/'summary.json',result)
    print(result['stats'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

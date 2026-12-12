"""Out-of-setting height repeat after changing the contact response."""
from dataclasses import asdict, replace
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1298_apex_check as C
from .tt4_transfer_trial import _hash, _read, _write

A,P = C.A,C.P
ROOT = Path('artifacts/tt1320_soft_rebound')
PLAN = ROOT/'protocol.json'
SOFT = replace(A.PHYSICS,mass=.88,stiffness=.82,damping=1.14,friction=1.15)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    files = [Path(__file__),C.PLAN,C.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seeds=list(range(1320121201,1320121205)),physics=asdict(SOFT),
             method='Repeat the TT1298 test and gate exactly on a new ball '
             'and softer, more damped impact with unchanged wind and drive. '
             'New releases. Include an online nominal body ablation on the '
             'first seed as a secondary control. Stop if both online and '
             'frozen fail to reach ten flights on the first two releases. '
             'Published TT1298 report remains separate.')
    _write(PLAN,p)


def run(index,slot):
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN),patch.object(A,'PHYSICS',SOFT):
        C.run(index,slot)
        if int(index)==0:
            d = ROOT/'nominal'
            d.mkdir(exist_ok=True)
            _write(d/'protocol.json',dict(_read(ROOT/'0/protocol.json'),arms=['nominal']))
            with patch.multiple(A,ROOT=d,PLAN=d/'protocol.json'):
                A.run('wrist',slot)


def report():
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN):
        result = C.compare(ROOT)
    d = ROOT/'nominal'
    z = _read(d/'wrist-nominal.json.gz')
    assert z['protocol']==_hash(d/'protocol.json')
    assert _read(d/'protocol.json')==dict(_read(ROOT/'0/protocol.json'),arms=['nominal'])
    assert z['trial']['events'][0]==_read(ROOT/'0/wrist-carry.json.gz')['trial']['events'][0]
    result.update(nominal=len(P.flights(z)),nominal_digest=_hash(d/'wrist-nominal.json.gz'))
    _write(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

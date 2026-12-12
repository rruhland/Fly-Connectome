from pathlib import Path
import sys
from scripts.experimental.tt4_transfer_trial import _read,_hash

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(_limit,5000))
from scripts.experimental import tt2021_phase_carry as H
sys.setrecursionlimit(_limit)
C = H.C


def test_release_transition_and_unmatched_memory():
    s = C.report()
    assert s==_read(C.ROOT/'summary.json') and not s['passed'] and not s['specific']
    assert s['stats']['motor']['counts']==[1,14,11,13]
    assert s['stats']['rotated']['ten']==4
    assert _read(C.ROOT/'R-motor.json.gz')['trial']['score']==12
    assert s['stats']['motor']['mae']==s['stats']['locked']['mae']


def test_later_transfer_and_first_rise():
    p = _read(H.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    s = H.report()
    assert s==_read(H.ROOT/'summary.json')
    assert s['counts']['reset']==[8,14,3,14]

"""Independent native practice snapshots for the harder depth distribution."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2082_depth_audit as J, tt2041_expand_practice as E
from .tt4_transfer_trial import _hash,_read,_write

P,D = J.P,E.D
ROOT = Path('artifacts/tt2083_depth_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (D,D.B,D.P,D.P.E,J,P,P.partner,E)]
    paths += [Path(__file__),J.ROOT/'summary.json',P.ROOT/'online/protocol.json']
    groups = []
    for i in range(12):
        f = P.ROOT/'online'/f'fixed-{i:02}.json.gz'
        paths.append(f)
        for j,pt in enumerate(_read(f)['points']):
            rows = list(D.B.point_rows(pt,i,'tt2081'))[1:]
            if rows:
                groups.append(dict(panel='tt2081',f=str(f),j=j,rows=rows))
    assert sum(len(g['rows']) for g in groups)==20
    _write(PLAN,dict(pins=E.W.T.G.B.A.pins(paths),groups=groups,offsets=[0],
        method='Reissue all twenty actual online earned receipts under TT2080. '
        'Record teacher-only states. Check public packet, award, touch and exit. '
        'Apply all 61 earlier movements as a coverage diagnostic. Original column '
        'is the executed player on these shots, including the five learned rises.'))


def study():
    return patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0],PANELS=dict(D.PANELS,tt2081=P.partner))


def capture():
    design()
    with study():
        D.run(0)
        assert not _read(ROOT/'summary.json')['errors']


def paired():
    with patch.object(E,'study',lambda slot:study()):
        E.run(0)


if __name__=='__main__':
    globals()[sys.argv[1]]()

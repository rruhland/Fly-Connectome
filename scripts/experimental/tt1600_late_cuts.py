"""Capture observed TT1543 follow-ups at control six with original physics."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1540_after_six as H, tt1543_late_response as F
from .tt4_transfer_trial import _read,_write,_hash

D,P = H.D,H.P
ROOT = Path('artifacts/tt1600_late_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(H.__file__),Path(F.__file__),H.PLAN,F.PLAN,
             F.ROOT/'prior.json',F.ROOT/'summary.json']
    jobs = []
    for i,h in enumerate(_read(F.ROOT/'prior.json')['files']):
        f = F.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = [dict(r,f=str(f),j=j,k=r['leg']) for r in D.B.point_rows(pt,i,'1543') if r['leg']]
            if rows:
                jobs.append(rows)
    assert sum(map(len,jobs))==29
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},jobs=jobs,
        method='Reconstruct all prior TT1543 earned follow-ups at +6 exactly as TT1540. '
        'Verify public encoder angles, prior awards, touches and departure velocities. '
        'The resulting snapshots are available only to a training referee.'))


def run(slot):
    with patch.multiple(H,ROOT=ROOT,PLAN=PLAN,DATA=DATA):
        H.run(slot)


def load(m):
    with patch.multiple(H,ROOT=ROOT,PLAN=PLAN,DATA=DATA):
        yield from H.load(m)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

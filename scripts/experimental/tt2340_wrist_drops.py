"""Transfer a new wrist registration from table games to first drops."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2202_first_descent as D, tt2256_wrist_cross as X
from .tt4_transfer_trial import _read,_write,_hash

E = D.E
ROOT = Path('artifacts/tt2340_wrist_drops')
PLAN = ROOT/'protocol.json'


def pins(files):
    return {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}


def design():
    ROOT.mkdir()
    p = _read(D.PLAN)
    files = [Path(__file__),Path(D.__file__),D.PLAN,Path(X.__file__),X.PLAN,
             X.FIT,X.DATA,X.ROOT/'fit.json']
    p['pins'].update(pins(files))
    _write(PLAN,dict(p,roles=['cross'],method='Historical AA through AH releases. '
        'Start each drop from table memory. Replace TT1960 registration with '
        'TT2256 registration and retain TT2182 within-drop control. Compare '
        'wrist positions on identical frames using both calibrations on both '
        'sets of trajectories. Truth is reserved for offline scoring.',
        gate='Reduce mean Euclidean position error over all matched frames, '
        'add at least one ten-flight release, and keep at least as many runs '
        'reaching the 270-command cap. Count only uninterrupted flights.'))


def player(nominal,limits,lens,role):
    return D.X.player(nominal,limits,_read(X.FIT),role)


def run(slot):
    slot = int(slot)
    with (patch.multiple(E,ROOT=ROOT,PLAN=PLAN,PROFILES=D.PROFILES,JOBS=D.JOBS[slot::4],ROLES=['cross']),
          patch.object(D.C.M,'player',player)):
        E.run('cross',slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

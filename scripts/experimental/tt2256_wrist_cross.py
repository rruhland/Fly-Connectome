"""Counter-rotate the wrist relative to the prior scan to expose new bearings."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2255_wrist_scan as scan
from .tt4_transfer_trial import _read,_write,_hash

A,B,P = scan.A,scan.B,scan.P
ROOT = Path('artifacts/tt2256_wrist_cross')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'cross.json'
DATA = ROOT/'cross.npz'


def capture():
    ROOT.mkdir()
    files = [Path(__file__),Path(scan.__file__),scan.PLAN,scan.DATA,A.PLAN,Path(A.__file__),
             B.ROOT/'survey.json',A.P.FIT,A.S.PLAN,A.scores.SUMMARY,*map(A.S.path,range(A.G.N))]
    _write(PLAN,dict(pins={str(f):_hash(f) for f in files},
        method='TT2255 still failed angular conditioning. Keep the public pan '
        'and reverse the roll to increase bearing diversity. Same 18 exposures '
        'and every third exposure held. Same area, conditioning, optical and '
        'paired game gates as TT2255. Use only this scan for calibration.'))
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',B.target_drawing),
          P.B.env(0) as (venue,hardware)):
        arena = venue[0]
        assert B.baseline.survey(P.H.initial(venue[3].wrist))==_read(B.ROOT/'survey.json')
        arena.reset(render=False)
        frames,encoders = [],[]
        command = np.array([.32,.08,.10,0.,.32,0.])
        for t in range(35):
            if t%2==0:
                frames.append(arena.render_wrist())
                encoders.append(arena.joints.copy())
            if t<34:
                _,_,terminated,truncated,_ = arena.step(command,render=False)
                assert not (terminated or truncated)
        np.savez_compressed(DATA,rgb=frames,encoders=encoders,command=command)
    result = calibrate()
    _write(ROOT/'fit.json',result)
    print(result,flush=True)
    assert result['held']>=6 and result['held_px']<result['prior_px']
    _write(FIT,result['checkpoint'])


def calibrate():
    with patch.object(scan,'DATA',DATA):
        return scan.calibrate()


def run(slot):
    with patch.multiple(A,ROOT=ROOT,PLAN=PLAN,FIT=FIT,calibrate=calibrate):
        A.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

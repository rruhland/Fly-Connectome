"""Replay moving table feeds with the public lens pair and retain optical evidence."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import tt1570_moving_table as M, tt1265_oblique as O
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1620_wrist_approach')
OPTIONS = [0., -.15, .15, -.30, .30, -.45, .45]


def reading(left, wrist, frames):
    x = M.V._sight(frames['left'])
    y = M.V.native_ball_pixels(frames['right'])
    raw = M.V._sight(frames['right'])
    oblique = O.silhouette(wrist,y)
    stereo = M.V.hybrid(left,wrist,x,y)
    return dict(pixels=y.area if y else 0, clipped=bool(y and y.clipped),
                compact=raw is not None, oblique=oblique is not None,
                stereo=None if stereo is None else stereo.tolist(),
                left=x is not None)


def record(venue, shot, phase, roll):
    a,cam,left,wrist,hw = venue
    q = np.array(M.HOME)
    q[4] += roll
    capture = cam.capture
    optics, truth = [], []

    def snap():
        frames = capture()
        optics.append(reading(left,wrist.at(a.joints.copy()),frames))
        truth.append(a.ball.copy().tolist())
        return frames

    with patch.object(M,'HOME',tuple(q)):
        with patch.object(cam,'capture',snap):
            z = M.episode(a,shot,phase,(cam,left,wrist))
        proof = M.episode(a,shot,phase)
    assert proof.pop('events')==z['events']
    assert np.array_equal(z['history'][0]['q'],q)
    return dict(z,**proof,hardware=hw,shot=shot,phase=phase,roll=roll,
                optics=optics,truth=truth)


def run(slot):
    ROOT.mkdir(exist_ok=True)
    files = [M.PLAN,Path(M.__file__),Path(__file__),Path(O.__file__),
             Path(M.V.__file__),M.ROOT/'trial-0.json.gz',M.J.FIT]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    rows = []
    with M.setup(int(slot)) as venue:
        M.DRIVE.install(venue[0])
        for i,roll in enumerate(OPTIONS):
            z = record(venue,M.T.offers()[6],0.,roll)
            if i==0:
                ref = _read(M.ROOT/'trial-0.json.gz')
                assert z['rgb']==ref['rgb'] and z['history']==ref['history']
            f = ROOT/f'roll-{i}.json.gz'
            _write(f,z)
            row = dict(roll=roll,source=_hash(f),**{k:sum(bool(r[k]) for r in z['optics'][:16])
                for k in ('compact','oblique','stereo','pixels')})
            rows.append(row)
            print(row,z['physical'],flush=True)
    _write(ROOT/'summary.json',dict(rows=rows,pins=pins))


if __name__=='__main__':
    run(sys.argv[1])

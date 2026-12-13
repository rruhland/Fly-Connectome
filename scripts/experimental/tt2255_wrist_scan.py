"""Increase angular span by moving the arm during public fixture calibration."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2254_wrist_area as A
from .tt4_transfer_trial import _read, _write, _hash

B, P = A.B, A.B.P
ROOT = Path('artifacts/tt2255_wrist_scan')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'scan.json'
DATA = ROOT/'wrist.npz'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(A.__file__),A.PLAN,A.P.FIT,B.ROOT/'survey.json']
    _write(PLAN,dict(pins={str(f):_hash(f) for f in files},
        method='TT2254 failed angular conditioning. Repeat the public fixture '
        'sweep with a longer pan and roll, recording at 30 Hz. Reserve every '
        'third frame. Preserve angular conditioning and coverage thresholds. '
        'Compare all and filtered registration on the same complete held marks. '
        'Run TT2254 paired game and reissue plan with this new calibration. '
        'Compare resulting historical games to TT2251.',
        gate='Require at least six complete held sightings and improved '
        'held reprojection vs TT1960 before games. Seek fewer immediate '
        'failures and higher median on eight matched starts.'))


def capture():
    design()
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',B.target_drawing),
          P.B.env(0) as (venue,hardware)):
        arena = venue[0]
        assert B.baseline.survey(P.H.initial(venue[3].wrist))==_read(B.ROOT/'survey.json')
        arena.reset(render=False)
        frames,encoders = [],[]
        command = np.array([.32,.08,.10,0.,-.32,0.])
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
    nominal = B.audit.survey(_read(B.ROOT/'survey.json'))
    train,held,raw,counts = [],[],[],[]
    with np.load(DATA) as f:
        for i,(q,frame) in enumerate(zip(f['encoders'],f['rgb'],strict=True)):
            all_marks = list(B.observe(frame))
            points = [(p,s) for p,s in all_marks if .7<=A.coverage(nominal.at(q),p,s)<=1.3]
            counts.append([len(all_marks),len(points)])
            if i%3==2:
                held.append((q,points))
            else:
                train.append((q,points))
                raw.append((q,all_marks))
    model = A.fit(nominal,train)
    return dict(checkpoint=model,counts=counts,held=sum(len(p) for _,p in held),
                held_px=B.rms_pixels(nominal,model,held),data=_hash(DATA),
                all_px=B.rms_pixels(nominal,A.fit(nominal,raw),held),
                prior_px=B.rms_pixels(nominal,_read(A.P.FIT),held))


def run(slot):
    with patch.multiple(A,ROOT=ROOT,PLAN=PLAN,FIT=FIT,calibrate=calibrate):
        A.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

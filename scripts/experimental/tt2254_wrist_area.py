"""Reject partially visible calibration targets using the surveyed sphere size."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2252_wrist_scores as scores
from .tt4_transfer_trial import _read, _write, _hash

S, P, G = scores.study, scores.P, scores.G
B = P.target
ROOT = Path('artifacts/tt2254_wrist_area')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'area.json'


def coverage(camera,position,sight):
    distance = np.linalg.norm(position-camera.eye)
    slant = np.linalg.norm(camera.ray(B.P.J.E.center(camera,sight)))
    return sight.area/(np.pi*(camera.focal*B.RADIUS/distance)**2*slant**3)


def fit(nominal, samples):
    # Known aperture, intrinsics and surveyed points leave only rotation.
    # Two nonparallel bearing directions constrain all three rotation axes.
    rays = []
    positions = set()
    for q,points in samples:
        view = nominal.at(q)
        for position,sight in points:
            positions.add(tuple(position))
            uv = B.P.J.E.center(view,sight)
            rays.append((view.ray(uv)@view.rotation.T,(position-view.eye)@view.rotation.T))
    if len(rays)<6 or len(positions)<2:
        raise ValueError('Insufficient complete calibration marks')
    observed,expected = B.unit(np.array(rays)).transpose(1,0,2)
    u,s,v = np.linalg.svd(expected.T@observed)
    if s[1]<.03*s[0]:
        raise ValueError('Calibration marks span too little angle')
    u[:,-1] *= np.linalg.det(u@v)
    return dict(rotation=(u@v).tolist(),count=len(rays),rows=[])


def calibrate():
    nominal = B.audit.survey(_read(B.ROOT/'survey.json'))
    train,held,ratios = [],[],[]
    with np.load(B.ROOT/'wrist.npz') as f:
        for tick,q,frame in zip(f['ticks'],f['encoders'],f['rgb'],strict=True):
            points = []
            for position,sight in B.observe(frame):
                ratio = float(coverage(nominal.at(q),position,sight))
                ratios.append(ratio)
                if .7<=ratio<=1.3:
                    points.append((position,sight))
            (train if tick in B.FIT_VIEWS else held).append((q,points))
    model = fit(nominal,train)
    return dict(checkpoint=model,ratios=ratios,held=sum(len(p) for _,p in held),
                held_px=B.rms_pixels(nominal,model,held),
                prior_px=B.rms_pixels(nominal,B.calibrate()['checkpoint'],held))


def path(i):
    return ROOT/f'game-{i}.json.gz'


def design():
    S.checked()
    ROOT.mkdir()
    files = [Path(__file__),S.PLAN,scores.SUMMARY,Path(scores.__file__),
             *map(S.path,range(G.N))]
    _write(PLAN,dict(pins={str(f):_hash(f) for f in files},
        method='Historical diagnostic after observing TT2251 outcomes and TT1960 '
        'residuals. Use the same four calibration images and reject marks outside '
        '70 to 130 percent expected apparent full area. Require two distinct '
        'nonparallel directions. Score remaining three images on complete marks '
        'only. Replay all eight TT2251 starts uncapped from their exact original '
        'pre-game memories, adjusting registration only. Reissue all actions.',
        gate='Seek fewer immediate failures and higher median before fresh testing.'))
    result = calibrate()
    _write(ROOT/'fit.json',result)
    _write(FIT,result['checkpoint'])
    print(result)


def run(slot):
    slot = int(slot)
    deck = S.checked()
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    assert _read(FIT)==calibrate()['checkpoint']
    with G.rig.setup(slot,'common134') as (env,_):
        hardware = G.rig.hardware(env[0])
        env[0].max_steps = 1000000
        limits = [v.tolist() for v in env[5]]
        angle = B.P.H.C.grade_error(B.P.J.E.Registration(_read(FIT)),env[3],env[4],env[0].joints.copy())
        for i in range(slot,G.N,4):
            assert hardware == _read(S.path(i))['hardware']
            with patch.object(G.panel.phase.L,'WristOnly',G.TRACKERS['retained']):
                game = G.panel.play(env,FIT,P.player(),S.start(i),deck,'retained',i,None,float('inf'))
            actor = P.player()
            actor.restore(S.start(i))
            records = []
            for point in game['points']:
                rec = S.W.replay(env,FIT,point)
                S.W.reconstruct(actor,rec,point,limits)
                records.append(rec)
            assert game['end']==actor.checkpoint()
            _write(path(i),dict(game,hardware=hardware,protocol=_hash(PLAN),limits=limits,
                                records=records,evaluation_only_angle_deg=angle))
            print(i,game['returns'],angle,flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

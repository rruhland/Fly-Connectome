"""Fixed roll at a moving table calibration pose. Causal observations only."""
from math import ceil
from pathlib import Path
import sys
import time

import numpy as np

from . import tt1620_wrist_approach as A
from .tt4_transfer_trial import _hash,_read,_write

M = A.M
ROOT = Path('artifacts/tt1621_roll_transfer')
PLAN = ROOT/'protocol.json'
ROLL = .30
ARMS = ('original','rolled')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(M.PLAN)
    files = [Path(__file__), Path(A.__file__), A.ROOT/'summary.json', M.PLAN,
             Path(A.O.__file__),Path(M.T.T.__file__)]
    files += list(A.ROOT.glob('roll-*.json.gz'))
    cases = []
    for i,job in enumerate(p['jobs']):
        if job['role']=='test':
            cases.append(dict(old=i,shot=M.T.offers()[job['index']],phase=job['phase']))
            files.append(M.ROOT/f'trial-{i}.json.gz')
    for n,index in enumerate((2,4,6,8)):
        for side in (-1,1):
            shot = dict(M.T.offers()[index],id=162100+len(cases),pos_x=.020*side)
            cases.append(dict(old=None,shot=shot,phase=float((n+.25)*np.pi/2)))
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(cases=cases,arms=ARMS,roll=ROLL,pins=pins,
        method='After inspecting the single TT1620 development feed, select '
        '+0.30 rad for a wider view with more large components than +0.15 '
        'and a smaller face rotation than +0.45. Freeze the wrist assembly, '
        'intrinsics, TT1110 registration, TT1570 arm drive and feeds. '
        'Compare original pose to roll on eight historical TT1570 held strokes '
        'then eight new lateral strokes with different phases. Score 12 '
        'frames immediately before first impact. Separate raw paired rays '
        'from short causal projections. Native truth for grading only. '
        'Require all contacts clean, >50% of the last 12 samples within '
        '15 mm via stereo or short prediction, and at least twice as many '
        'accurate direct stereo samples as original on each group.'))


def positions(optics):
    """Use current synchronized sights. Bridge up to ten ticks of absence."""
    track = []
    observations = []
    for i,r in enumerate(optics):
        stereo = r['stereo'] if r['oblique'] else None
        if stereo is not None:
            if track and (i-track[-1][0]>10 or stereo[2]<.8):
                track = []
            track.append([i,*stereo])
            observations.append(('stereo',stereo))
        elif len(track)>=4 and i-track[-1][0]<=10:
            p,v = M.T.T.ballistic(track[-6:],9.81)
            dt = (i-track[-1][0])/60
            point = p+dt*v-[0,0,.5*9.81*dt**2]
            observations.append(('forecast',point.tolist()))
        else:
            observations.append(('absent',None))
    return observations


def run(slot):
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    start = time.process_time()
    with M.setup(int(slot)) as venue:
        M.DRIVE.install(venue[0])
        for i,case in enumerate(plan['cases']):
            for arm,roll in zip(ARMS,[0.,ROLL]):
                z = A.record(venue,case['shot'],case['phase'],roll)
                if arm=='original' and case['old'] is not None:
                    ref = _read(M.ROOT/f"trial-{case['old']}.json.gz")
                    assert z['rgb']==ref['rgb'] and z['history']==ref['history']
                _write(ROOT/f'{i}-{arm}.json.gz',dict(z,protocol=_hash(PLAN)))
            print(i,round(time.process_time()-start,1),flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

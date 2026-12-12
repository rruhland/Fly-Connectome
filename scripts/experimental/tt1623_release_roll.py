"""Historical follow-up. Return the paddle to its original roll on a visual cue."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import sys

import numpy as np

from . import tt1622_roll_review as C
from .tt4_transfer_trial import _hash, _read, _write

R = C.R
A = R.A
M = A.M
ROOT = Path('artifacts/tt1623_release_roll')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f)
            for f in (R.PLAN,R.ROOT/'summary.json',Path(__file__),Path(C.__file__))}
    _write(PLAN,dict(pins=pins,method='Historical repeat of TT1621. '
        'From +0.30 roll, restore the original angle over five commands '
        'beginning one tick after a paired sight within about 29 cm of the '
        'ready paddle depth. Seek mean absolute lateral exit speed below '
        '0.2 m/s and at least 70% of the final 12 center estimates within '
        '15 mm in each group. Require every impact.'))


def release(sight):
    return sight['oblique'] and sight['stereo'] is not None and sight['stereo'][1]<-.73


def delta(t, cue, stride):
    return -R.ROLL/(5*stride) if cue is not None and 1<=t-cue<=5 else 0.


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    read, base = A.reading, M.command
    with M.setup(int(slot)) as venue:
        M.DRIVE.install(venue[0])
        for i,case in enumerate(_read(R.PLAN)['cases']):
            cue = None
            tick = None

            def observe(*args):
                nonlocal cue
                sight = read(*args)
                if cue is None and release(sight):
                    cue = tick
                return sight

            def command(t, phase, stride):
                nonlocal tick
                tick = t
                u = base(t,phase,stride)
                u[4] = delta(t,cue,stride)
                assert abs(u[4])<.8
                return u

            with patch.object(A,'reading',observe), patch.object(M,'command',command):
                z = A.record(venue,case['shot'],case['phase'],R.ROLL)
            _write(ROOT/f'{i}.json.gz',dict(z,protocol=_hash(PLAN),cue=cue))
            print(i,cue,flush=True)


def analyze():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    pairs = _read(R.ROOT/'summary.json')['pairs']
    rows = []
    for i,case in enumerate(_read(R.PLAN)['cases']):
        f = ROOT/f'{i}.json.gz'
        z = _read(f)
        cue = next((j for j,v in enumerate(z['optics'],14) if release(v)),None)
        assert z['cue']==cue
        for t,h in enumerate(z['history']):
            u = M.command(t,case['phase'],z['stride'])
            u[4] = delta(t,cue,z['stride'])
            assert u.tolist()==h['command']
        with patch.object(R,'PLAN',PLAN):
            row = C.trial(f,case,R.ROLL)
        samples = [z]
        for arm in R.ARMS:
            source = R.ROOT/f'{i}-{arm}.json.gz'
            assert _hash(source)==pairs[i][arm]['source']
            samples.append(_read(source))
        speeds = [next((v['velocity'][0] for v in s['events'] if v['kind']=='separation'
                  and v['collider']=='learner_racket'),None) for s in samples]
        rows.append(dict(row, cue=cue, speed_x=speeds, group=pairs[i]['group']))
    groups = {}
    passed = True
    for group in ('historical','lateral'):
        selected = [r for r in rows if r['group']==group]
        s = C.summary(selected)
        if s['clean']==len(selected):
            s['mean_abs_x'] = [mean(abs(r['speed_x'][i]) for r in selected) for i in range(3)]
            passed &= s['mean_abs_x'][0]<.2 and s['total_good']>=.7*s['frames']
        else:
            passed = False
        groups[group] = s
    return dict(protocol=_hash(PLAN),rows=rows,groups=groups,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        out = analyze()
        print(out['groups'],out['passed'])
        _write(ROOT/'summary.json',out)
    else:
        globals()[sys.argv[1]](*sys.argv[2:])

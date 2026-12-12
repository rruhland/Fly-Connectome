"""Prospective table check of the TT1623 sight-triggered wrist return."""
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import numpy as np

from . import tt1623_release_roll as W
from .tt4_transfer_trial import _hash,_read,_write

M, A, C, R = W.M, W.A, W.C, W.R
ROOT = Path('artifacts/tt1670_new_approach')
PLAN = ROOT/'protocol.json'
ARMS = ('original','held','release')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(R.PLAN)['pins']
    files = [Path(m.__file__) for m in (W,A,C,R,M,sys.modules[__name__])]
    files += [R.PLAN,W.PLAN,W.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = []
    for n,(speed,h) in enumerate([(1.93,1.47),(2.09,1.346),(2.39,1.358),(2.59,1.497)]):
        for j,sign in enumerate((-1,0,1)):
            i = 3*n+j
            shot = dict(M.T.offer(speed,h,-1.,x=.026*sign),id=167000+i,
                        vel_x=-.034*sign+.006*(-1)**n)
            cases.append(dict(shot=shot,phase=float((i*.61803399+.13)%1*2*np.pi)))
    _write(PLAN,dict(pins=pins, cases=cases,arms=ARMS,
        method='Repeat TT1623 on 12 new trajectories crossing four speed and '
        'height pairs with three small side velocities and new stroke phases. '
        'Reissue every stroke and keep all outcomes. Require all clean '
        'contacts and visual triggers, at least 70% accurate centers in '
        'last 12 frames of release, twice as many accurate centers as '
        'original, mean absolute release lateral speed below .2 m/s and '
        'below half the speed from holding the viewing angle.'))


def record(venue, case, arm):
    read, base = A.reading, M.command
    cue = tick = None

    def observe(*args):
        nonlocal cue
        sight = read(*args)
        if cue is None and W.release(sight):
            cue = tick
        return sight

    def command(t, phase, stride):
        nonlocal tick
        tick = t
        u = base(t,phase,stride)
        if arm=='release':
            u[4] = W.delta(t,cue,stride)
        assert abs(u[4])<.8
        return u

    with patch.object(A,'reading',observe), patch.object(M,'command',command):
        z = A.record(venue,case['shot'],case['phase'],0. if arm=='original' else R.ROLL)
    return dict(z,protocol=_hash(PLAN),cue=cue,arm=arm)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    with M.setup(int(slot)) as venue:
        M.DRIVE.install(venue[0])
        for i,case in enumerate(p['cases']):
            for arm in ARMS:
                _write(ROOT/f'{i}-{arm}.json.gz', record(venue,case,arm))
            print(i,flush=True)


def analyze():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    rows, groups = [], {}
    for i,case in enumerate(p['cases']):
        group = dict(index=i)
        for arm in ARMS:
            f = ROOT/f'{i}-{arm}.json.gz'
            z = _read(f)
            assert z['arm']==arm
            cue = next((j for j,v in enumerate(z['optics'],14) if W.release(v)),None)
            assert z['cue']==cue
            for t,h in enumerate(z['history']):
                u = M.command(t,case['phase'],z['stride'])
                if arm=='release':
                    u[4] = W.delta(t,cue,z['stride'])
                assert h['command']==u.tolist()
            with patch.object(R,'PLAN',PLAN):
                evidence = C.trial(f,case,0. if arm=='original' else R.ROLL)
            vx = next((v['velocity'][0] for v in z['events'] if v['kind']=='separation'
                       and v['collider']=='learner_racket'),None)
            group[arm] = dict(evidence,cue=cue,vx=vx)
            if arm=='held':
                held = z
            if arm=='release' and cue is not None:
                assert cue==held['cue'] and held['history'][:cue+1]==z['history'][:cue+1]
        rows.append(group)
    for arm in ARMS:
        selected = [r[arm] for r in rows]
        stats = C.summary(selected)
        if all(r['vx'] is not None for r in selected):
            stats['abs_vx'] = mean(abs(r['vx']) for r in selected)
        groups[arm] = stats
    a,b,c = [groups[k] for k in ARMS]
    passed = (all(s['clean']==len(rows) for s in groups.values())
              and all(r['release']['cue'] is not None for r in rows)
              and c['total_good']>=.7*c['frames'] and c['total_good']>=2*a['total_good']
              and c['abs_vx']<min(.2,.5*b['abs_vx']))
    return dict(protocol=_hash(PLAN),rows=rows,groups=groups,passed=passed)


def report():
    out = analyze()
    print(out['groups'],out['passed'])
    _write(ROOT/'summary.json',out)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

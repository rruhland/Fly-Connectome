"""Score optical observations after capture. Native ball centers are evaluation only."""
from pathlib import Path
from statistics import median

import numpy as np

from . import tt1621_roll_transfer as R
from .tt4_transfer_trial import _hash, _read, _write


def error(p, actual):
    return None if p is None else float(1000*np.linalg.norm(np.subtract(p,actual)))


def trial(path, case, roll):
    z = _read(path)
    assert z['protocol']==_hash(R.PLAN) and z['shot']==case['shot']
    assert z['phase']==case['phase'] and z['roll']==roll
    assert z['samples']==8*len(z['history'])
    assert z['hardware']['blade_grip_m']>.0025 and z['hardware']['blade_module_m']>0
    audit = R.M.T.audit(z['events'])
    assert all(z['physical'][k]==v for k,v in audit.items())
    estimates = R.positions(z['optics'])
    clean = all(audit.get(k) for k in ('incoming','clean','detached'))
    rows = []
    if clean:
        stop = R.ceil(z['physical']['onset_tick'])
        for j in range(stop-12,stop):
            i = j-14
            assert 0<=i<len(estimates)
            r = z['optics'][i]
            mode, point = estimates[i]
            target = z['truth'][i]
            rows.append(dict(j=j, pixels=r['pixels'], compact=r['compact'], oblique=r['oblique'],
                mode=mode, error_mm=error(point,target),
                monocular_mm=error(z['history'][j]['wrist'],target)))
    return dict(source=_hash(path), clean=clean, frames=rows,
                offset_mm=audit.get('offset_xz_mm'),samples=z['samples'])


def good(value):
    return value is not None and value<=15.


def summary(rows):
    frames = [v for r in rows for v in r['frames']]
    stereo = [v['error_mm'] for v in frames if v['mode']=='stereo']
    projections = [v['error_mm'] for v in frames if v['mode']=='forecast']
    return dict(frames=len(rows)*12, clean=sum(r['clean'] for r in rows),
        orange=sum(v['pixels']>0 for v in frames), compact=sum(v['compact'] for v in frames),
        mono_good=sum(good(v['monocular_mm']) for v in frames),
        stereo=len(stereo), stereo_good=sum(map(good,stereo)),
        stereo_median_mm=median(stereo) if stereo else None,
        projected=len(projections), projected_good=sum(map(good,projections)),
        projected_median_mm=median(projections) if projections else None,
        total_good=sum(good(v['error_mm']) for v in frames),
        final_good=sum(bool(r['frames']) and good(r['frames'][-1]['error_mm']) for r in rows))


def analyze():
    plan = _read(R.PLAN)
    assert all(_hash(Path(f))==v for f,v in plan['pins'].items())
    pairs = []
    for i,case in enumerate(plan['cases']):
        group = 'lateral' if case['old'] is None else 'historical'
        pair = dict(group=group,index=i)
        for arm,roll in zip(R.ARMS,(0.,R.ROLL),strict=True):
            pair[arm] = trial(R.ROOT/f'{i}-{arm}.json.gz',case,roll)
        pairs.append(pair)
    groups = {}
    passed = True
    for group in ('historical','lateral'):
        selected = [p for p in pairs if p['group']==group]
        groups[group] = {arm:summary([p[arm] for p in selected]) for arm in R.ARMS}
        a,b = [groups[group][k] for k in R.ARMS]
        passed &= (a['clean']==b['clean']==len(selected) and
                   b['total_good']>b['frames']/2 and b['stereo_good']>=2*a['stereo_good'])
    return dict(protocol=_hash(R.PLAN),code=_hash(Path(__file__)),pairs=pairs,groups=groups,passed=passed)


if __name__=='__main__':
    z = analyze()
    print(z['groups'],z['passed'])
    _write(R.ROOT/'summary.json',z)

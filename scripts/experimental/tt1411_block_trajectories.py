"""Diagnose all nine TT1396 blocks and public observations preceding them."""
from pathlib import Path
import numpy as np
from . import tt1410_short_preparation as trial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1411_block_trajectories')
R = trial.M.R


def inspect(arm,slot,pt,k,w):
    t = w['t']
    q = np.array([r['q'] for r in w['ticks']])
    pre = [r['x'] for r in w['pre']]
    assert len(pre)==14
    first = lambda condition:next((i-14 for i,x in enumerate(pre) if x and condition(x)),None)
    seen = first(lambda x:x[4]<-.85)
    block = first(trial.M.D.left)
    row = dict(slot=slot,leg=k,launch=pt['card']['id'],paid=pt['credit'][k]['legal'],
        delay=trial.delay(pt,t),seen=seen,block=block,track=pre,onset_q=q[0].tolist(),
        onset_ref=w['ticks'][0]['ref'],time=t)
    events = [e for e in pt['events'] if e['step']>t]
    contact = next((e for e in events if e['kind']=='contact'),None)
    if not contact:
        return dict(row, reason='miss', separation=None)
    c = contact
    sep = events[events.index(c)+1]
    assert sep['collider']=='learner_racket'
    j = c['step']-1-t
    u = c['time']*60-t-.125-j
    assert -.00001<=u<1
    q_touch = q[j]*(1-u)+q[j+1]*u
    center,n = R.frame(arm,q_touch)
    n = n[0]
    offset = R.incoming(c,c['time']-1/480)-center[0]
    speed = np.diff(R.frame(arm,q[j:j+2])[0],axis=0)[0]*60
    return dict(row,reason='legal' if row['paid'] else events[-1]['reason'],
        touch_plus=j+u,contact=c,separation=sep,tilt_deg=float(np.degrees(np.arcsin(n[2]))),
        yaw_deg=float(np.degrees(np.arctan2(n[0],n[1]))),velocity=speed.tolist(),
        encoder=q_touch.tolist(),offset_mm=(offset*1000).tolist(),
        radius_mm=float(1000*np.linalg.norm(np.cross(offset,n))),
        center_error_mm=float(1000*np.linalg.norm(c['racket']-center[0])))


def run():
    plan = _read(trial.PLAN)
    assert trial.design()==plan
    arm = R.rotary.Arm()
    rows = [inspect(arm,*args) for args in trial.cases()]
    results = _read(trial.ROOT/'summary.json')
    assert results['protocol']==_hash(trial.PLAN)
    late = [r for r in rows if r['delay']<=14]
    gains = 0
    for a,b in zip(late,results['rows'],strict=True):
        assert a['slot']==b['slot'] and a['leg']==b['leg']
        np.testing.assert_allclose(a['separation']['velocity'],b['departure'][0],atol=1.e-7)
        baseline,_,_,both,reverse = b['radius_mm']
        gains += 0<=both<baseline and (reverse<0 or both<reverse)
    paid = np.array([r['legal'] for r in results['rows']])
    follows = paid[[r['slot'] in (15,19) for r in late]]
    ROOT.mkdir(exist_ok=True)
    report = dict(script=_hash(Path(__file__)),pilot=_hash(trial.ROOT/'summary.json'),
        rows=rows,improved=gains,wins=paid.sum(0).tolist(),repeat=follows.sum(0).tolist(),
        passed=bool(gains>=3 and follows[:,3].any()))
    _write(ROOT/'summary.json',report)
    for r in rows:
        print(r['slot'],r['leg'],r['delay'],r['seen'],r['block'],r['reason'],round(r.get('radius_mm',0)))
    print(report['wins'],report['passed'])


if __name__=='__main__':
    run()

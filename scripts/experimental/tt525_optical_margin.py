"""Measure actual optical landing slack for independently observed paired actions."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from . import tt516_tilt_trials as T,tt416_optical_departure as optical
from .tt29_rally_physics import TABLE_TOP,NET_TOP
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt525_signed_margin')
PAIRS=ROOT/'paired-optical.json'
WIDTH=.7625;DEPTH=1.37

def shift(t):
    return t*60.

def first_public_settlement(events,leg,cut):
    """Only the public referee code and timing; no event ball, racket, or spin data."""
    j=-1;owned=False
    for e in events:
        if e['kind']=='legal_return':
            if e['side']==-1:
                j+=1
                if owned:break
                if j==leg:owned=True
            elif owned:
                return 'legal',shift(e['time'])
        elif owned and e['kind']=='point':
            return e['reason'],shift(e['time'])
    return 'unresolved',None

def bounds(p):
    return [p[1],DEPTH-p[1],WIDTH-abs(p[0])]

def at_mark(w,t):
    common=[(i,p) for i,p in w if abs(i-t)<=3. and abs(p[2]-TABLE_TOP)<.13]
    if not common:return None
    for (a,x),(b,y) in zip(common,common[1:]):
        if b-a<=4 and a<=t<=b and x[1]<=y[1]+.008:
            return x+(t-a)/(b-a)*(y-x),'referee_interpolated'
    c,x=min(common,key=lambda e:abs(e[0]-t))
    if abs(c-t)<=2.05:
        return x,'referee_near_frame'
    return None

def descending(w):
    for (a,x),(b,y) in zip(w,w[1:]):
        if b-a<=4 and x[2]>=TABLE_TOP>=y[2] and x[2]-y[2]>.005 and y[1]>x[1]:
            t=(x[2]-TABLE_TOP)/(x[2]-y[2])
            return x+t*(y-x),'optical_height_crossing'
    return None

def trace(rows,cut,settle):
    max_tick=cut+105 if settle is None else min(cut+105,settle+2.25)
    vis=[(u['t'],np.asarray(u['x'])[:3]) for u in rows
         if cut<=u['t']<=max_tick and u['t']%2==0 and u['x'] is not None]
    # Flight reversal must be seen, not inferred from an official legal award.
    found=optical.describe(vis,cut);t0=found['clock']
    if t0 is None:return [],found
    good=[]
    for t,p in vis:
        if t<t0:continue
        if good and (t-good[-1][0]>6 or p[1]<good[-1][1][1]-.018):break
        good.append((t,p))
    return good,found

def measure(rows,cut,events,leg):
    grade,settle=first_public_settlement(events,leg,cut)
    w,det=trace(rows,cut,settle)
    p=at_mark(w,settle) if settle is not None and grade in ('legal','own_half') else None
    if p is None:p=descending(w)
    net=optical.crossings(w,(0.,))[0]
    mnet=None if net is None else net[2]-NET_TOP
    slack=None;lateral=None;used=None;coords=None;inside=None
    if p is not None:
        coords=p[0][:2].tolist();depth,min_far,lateral=bounds(p[0])
        slack=float(min(depth,min_far,lateral));used=p[1]
        inside=slack>=0
    combined=None
    if slack is not None and (mnet is not None or slack<0):
        combined=slack if mnet is None else min(mnet,slack)
    return dict(grade=grade,clock=settle,landing_x_y=coords,landing_estimator=used,net_clearance=mnet,
        signed_landing_slack=slack,bottleneck_slack=combined,trajectory_count=len(w),optical_status=det['status'],
        observed_net=net is not None,geometrically_in_bounds=inside,
        reason_missing=None if slack is not None else 'no_visible_reversal' if not w else 'no_observed_landing',
        observed_frontier=None if not w else float(max(p[1] for _,p in w)))

def paired():
    protocol=T.seal();out=[];files={}
    for c in protocol['cases']:
        if not T.get_case(c).exists():continue
        f=T.get_case(c);files[str(f)]=_hash(f);a=_read(f)
        if 'branches' not in a:
            out.append(dict(case=c,measurements=[],reason=a['summary']['missing']));continue
        z=[]
        for b in a['branches']:
            o=measure(b['public'],a['cut']['t'],b['events'],c['leg']);real=b['target']
            if real is None or real['legal']!=(o['grade']=='legal'):raise ValueError('Public owner attribution changed')
            z.append(dict(dose=b['amount'],actual_legal=real['legal'],actual_powered=real['powered'],actual_next=bool(
                b['next_own'] and b['next_own']['legal']),strict_incoming=b['incoming'],**o))
        if len({b['strict_incoming'] for b in z})!=1:raise ValueError('Nonidentical paired receiving ball')
        k=a['cut']
        out.append(dict(case=c,cue=k['key'],optics=k['x'],measurements=z))
    src=dict(input=_hash(T.RULE),same_law='TT503 vs independently issued TT511 bounded face composition',files=files,rows=out)
    ROOT.mkdir(exist_ok=True);_write(PAIRS,T.C.servo.util.normalize(src))
    return out

def inspect(rows):
    report={}
    for d in T.DOSE:
        both=Counter()
        for r in rows:
            q=next((v for v in r['measurements'] if v['dose']==d),None);b=next((v for v in r['measurements'] if not v['dose']),None)
            if q is None or b is None:continue
            strata=[f"{r['case']['role']}/{b['grade']}",f"all/{b['grade']}",'all']
            for s in strata:
                both[f'{s}/total']+=1
                both[f'{s}/landing']+=q['signed_landing_slack'] is not None
                both[f'{s}/net']+=q['observed_net']
                both[f'{s}/paired_landing']+=q['signed_landing_slack'] is not None and b['signed_landing_slack'] is not None
                both[f'{s}/paired_bottleneck']+=q['bottleneck_slack'] is not None and b['bottleneck_slack'] is not None
                if not b['actual_legal'] and q['actual_legal']:
                    both[f'{s}/new_actual_legal']+=1
                    both[f'{s}/new_actual_with_continuous_pair']+=q['signed_landing_slack'] is not None and b['signed_landing_slack'] is not None
        report[str(d)]=dict(both)
    _write(ROOT/'visibility.json',report)
    for d,r in report.items():print(d,{k:v for k,v in r.items() if k.count('/')<=1},flush=True)
    return report

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.parse_args();inspect(paired())

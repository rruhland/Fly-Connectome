"""Independent diagnostics for the published-award module and its native signed effects."""
import argparse
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt588_earn_once as T, tt462_streak_witness as V
from .tt4_transfer_trial import _hash, _read, _write

AUDIT=T.ROOT/'handoff-audit.json'
SIGNED=T.ROOT/'signed-witness.json.gz'


def first_awarded_landing(z):
    for q in z['points']:
        if not q['counted_times']:continue
        t=q['counted_times'][0]
        e=next(e for e in q['events']if e['kind']=='legal_return' and e['side']==1 and e['time']==t)
        return dict(location=e['location'],time=t)
    return None


def second(z):
    for q in z['points']:
        a=q['placements']['delivered']
        if not a:continue
        if len(a)<2:return None
        requested=q['placements']['requested'][1]['target']
        bounce=a[1]['near_bounce']['ball']
        ballistic=T.A.receipts.pair_result(q,1)['incoming']
        return dict(requested=requested,bounce=bounce,incoming=ballistic)
    return None


def check_control(z):
    prior=0;latched=False;sum_changed=0;nbase=0
    for point in z['points']:
        m=point['motor'];n=len(point['actions']);t=m['switch_clock']
        if t is None:
            assert m['last_active']==(None if latched else n-1)
            assert m['ordinary_clocks']==(n if latched else 0)
        else:
            assert not latched and point['counted_times']and m['last_active']==t
            assert m['ordinary_clocks']==n-t-1
            latched=True
        assert m['continuous_incumbent']==n
        assert m['prior_award']==(prior>0)
        sum_changed+=m['material'];nbase+=m['ordinary_clocks']
        prior=point['closing_count']
    return dict(material=sum_changed,ordinary=nbase)


def analyze():
    p=T.check();r=_read(T.REPORT);panels={}
    for stage,z in r['panels'].items():
        rows=[]
        for y in z['matched']:
            aa,bb=[_read(Path(f))for f in y['source']]
            x,w=second(aa),second(bb)
            d=float(np.linalg.norm(np.asarray(x['bounce'])[:2]-w['bounce'][:2])) if x and w else None
            s=check_control(bb)
            rows.append(dict(id=y['id'],scores=y['scores'],second=[x,w],second_bounce_shift_m=d,command_coverage=s))
            rows[-1].update(first_landed=[first_awarded_landing(z)for z in (aa,bb)],
                            fault=[z['points'][-1]['terminal']for z in (aa,bb)])
        pair=[v for v in rows if all(v['second'])]
        panels[stage]=dict(both_second=len(pair),
            same_draw=sum(v['second'][0]['requested']==v['second'][1]['requested']for v in pair),
            identical_incoming=sum(v['second'][0]['incoming']==v['second'][1]['incoming']for v in pair),
            median_second_bounce_shift_m=median(v['second_bounce_shift_m']for v in pair)if pair else None,
            ordinary=sum(q['command_coverage']['ordinary']for q in rows),rows=rows)
    z=dict(protocol=_hash(T.PLAN),result=_hash(T.REPORT),panels=panels)
    _write(AUDIT,z)
    print('TT588 native handoff audit',{k:{a:b for a,b in v.items()if a!='rows'}for k,v in panels.items()},flush=True)
    return r,z


def replay(core):
    os.sched_setaffinity(0,{core})
    r,a=analyze();p=T.check();S=T.A.S
    new=r['panels']['fresh']['matched']
    ret=r['panels']['retention']['matched']
    gain=max(new,key=lambda q:(len(q['first'])==2 and all(q['first'])and
                                 not q['first'][0]['legal']and q['first'][1]['legal'],
                                 q['scores'][1]-q['scores'][0]))
    loss=min(ret,key=lambda q:q['scores'][1]-q['scores'][0])
    rows=[]
    ready=_read(S.C.NEAR.source.PLAN)['ready']
    with (S.C.speed.fast_court(),V.court(ready)as (arena,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.A.DRAW)):
        for stage,q in (('fresh',gain),('retention',loss)):
            arms={}
            for role,f in zip(T.ROLES,q['source'],strict=True):
                raw=_read(Path(f))
                count=0;v=[]
                for point in raw['points']:
                    z=V.replay_point(arena,cad,point,role)
                    if not z['clearance']['clear']:raise ValueError('Articulated CAD failed')
                    count=V.validate_record(z,point,count)['closing']
                    v.append(z)
                if count!=raw['returns']or not raw['complete']:
                    raise ValueError('Inexact complete signed reissue')
                arms[role]=dict(count=count,source=f,sha256=_hash(Path(f)),points=v)
            rows.append(dict(stage=stage,id=q['id'],first=q['first'],arms=arms))
            print('TT588 exact signed CAD',stage,q['id'],[v['count']for v in arms.values()],flush=True)
    _write(SIGNED,dict(protocol=_hash(T.PLAN),result=_hash(T.REPORT),native=rows,near_actor=False,camera=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('mode',choices=('analyze','replay'))
    parser.add_argument('--core',type=int,default=3)
    where=parser.parse_args()
    if where.mode=='analyze':analyze()
    else:replay(where.core)

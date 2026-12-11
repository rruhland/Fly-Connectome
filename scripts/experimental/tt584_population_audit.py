"""Measure exactly shared first deliveries and independently reissue a complete TT584 score."""
import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt462_streak_witness as witness
from . import tt568_opening_departures as opening
from . import tt584_population_course as T
from .tt4_transfer_trial import _hash, _read, _write

EFFECT=T.ROOT/'matched-openings.json'
SIGNED=T.ROOT/'signed-full-witness.json.gz'


def one(t):
    if not any(q['placements']['delivered']for q in t['points']):return None
    if t.get('native_censored')and not t['returns']:return None
    return opening.first_arrival(t)


def difference(a,b):
    for ia,ib in zip(a['points'],b['points']):
        if ia['card']!=ib['card']or ia['shot']!=ib['shot']:
            return None
        for i,(x,y)in enumerate(zip(ia['actions'],ib['actions'])):
            if x!=y:
                d=np.subtract(y,x)
                return dict(point=ia['point_index'],clock=i,signed_deltas=d.tolist(),
                            rms=float(np.sqrt(np.mean(d[:5]**2))),peak=float(max(abs(d[:5]))))
    return None


def read_pairs():
    p=T.check();res=_read(T.REPORT)
    if not res['exam']:raise ValueError('No nonzero trained policy earned an independent final exam')
    rows={}
    for stage,pa in res['exam'].items():
        v=[]
        for i,(c,r)in enumerate(zip(p['exams'][stage],pa['rows'],strict=True)):
            a,b=[_read(Path(r[k]['tape']))for k in ('stock','trained')]
            d,j=T.context(p,c)
            for k,z in (('stock',a),('trained',b)):
                if r[k]['tape_sha256']!=_hash(Path(r[k]['tape'])):raise ValueError('Audit source changed')
                if not z.get('native_censored'):T.A.S.match.verify_stream(z,d,j)
            x,y=one(a),one(b)
            aligned=bool(x and y and (x['id'],x['incoming'])==(y['id'],y['incoming']))
            v.append(dict(id=c['id'],index=i,width=c['width'],first=[x,y],same_incoming=aligned,
                          first_signed_change=difference(a,b),outcomes=[a['returns'],b['returns']],
                          continuous=[max(len(q['counted_times'])for q in z['points'])for z in (a,b)],
                          source=[r[k]['tape']for k in ('stock','trained')]))
        rows[stage]=v
    return rows


def summarize(rows):
    q=[r for r in rows if r['same_incoming']]
    cat=Counter(' -> '.join(s['category']for s in r['first'])for r in q)
    effects=[np.subtract(r['first'][1]['departure']['velocity'],r['first'][0]['departure']['velocity']).tolist()
             for r in q if all(s['departure']for s in r['first'])]
    lose=[r['id']for r in q if r['first'][0]['legal']and not r['first'][1]['legal']]
    rescue=[r['id']for r in q if not r['first'][0]['legal']and r['first'][1]['legal']]
    return dict(enrolled=len(rows),exact=len(q),open_losses=lose,open_rescues=rescue,
         own_legal=[sum(r['first'][k]['legal']for r in q)for k in (0,1)],
         powered=[sum(r['first'][k]['powered']for r in q)for k in (0,1)],
         physical_departures=len(effects),median_xyz=[median(d[k]for d in effects)for k in (0,1,2)]if effects else None,
         first_changed_clocks=sum(r['first_signed_change']is not None for r in rows),
         terminal_categories=dict(cat),maximum_continuous=[max(r['continuous'][i]for r in rows)for i in (0,1)])


def report():
    rows=read_pairs()
    z=dict(protocol=_hash(T.PLAN),result=_hash(T.REPORT),
           panels={k:dict(overall=summarize(p),by_width={w:summarize([x for x in p if x['width']==w])for w
                in T.WIDTHS},rows=p)for k,p in rows.items()})
    _write(EFFECT,z)
    print({k:v['overall']for k,v in z['panels'].items()},flush=True)
    return z


def replay(core):
    os.sched_setaffinity(0,{core})
    p=report()
    fresh=p['panels']['fresh']['rows']
    old=p['panels']['retention']['rows']
    win=max(fresh,key=lambda r:(r['continuous'][1]>=100,
        r['same_incoming']and not r['first'][0]['legal']and r['first'][1]['legal'],
        r['outcomes'][1]-r['outcomes'][0],r['continuous'][1]))
    loss=min(old,key=lambda r:r['outcomes'][1]-r['outcomes'][0])
    S=T.A.S
    ready=_read(S.C.NEAR.source.PLAN)['ready']
    rows=[]
    with (S.C.speed.fast_court(),witness.court(ready)as (arena,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.A.DRAW)):
        for mode,r in [('fresh',win),('retention',loss)]:
            pair=[]
            for actor,source in zip(('stock','trained'),r['source'],strict=True):
                f=Path(source);q=_read(f)
                count=0;points=[]
                for step in q['points']:
                    v=witness.replay_point(arena,cad,step,actor)
                    count=witness.validate_record(v,step,count)['closing']
                    if not v['clearance']['clear']:raise ValueError('Independent articulated CAD found penetration')
                    points.append(v)
                if not q['complete']or count!=q['returns']:raise ValueError('Nonmatching completed signed trajectory')
                pair.append(dict(actor=actor,source=source,sha256=_hash(f),count=count,points=points))
            rows.append(dict(panel=mode,id=r['id'],first=r['first'],signed=pair))
            print('TT584 independently signed CAD replay',mode,r['id'],[a['count']for a in pair],flush=True)
    _write(SIGNED,dict(protocol=_hash(T.PLAN),effects=_hash(EFFECT),native=rows,
                       near_actor=False,camera=False))


if __name__=='__main__':
    q=argparse.ArgumentParser(__doc__);q.add_argument('stage',choices=('report','replay'))
    q.add_argument('--core',type=int,default=3);a=q.parse_args()
    if a.stage=='report':report()
    else:replay(a.core)

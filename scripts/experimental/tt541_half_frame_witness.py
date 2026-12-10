"""Second receive save and largest lateral loss, signed native controls only."""
from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

from . import tt541_half_frame_streaks as G, tt541_half_frame_report as R, tt462_streak_witness as W
from .tt4_transfer_trial import _hash, _read, _write

S=G.S
OUT=G.ROOT/'signed-witness.json'


def assigned():
    D=_read(R.RESULT)
    if D['plan_sha256']!=_hash(G.PLAN):
        raise ValueError('Fresh assessment changed')
    P=D['paired']['cases']
    save=max((r for r in P if any(
        e['receipt']==2 and e['paid']==[False,True] and e['powered'][1]
        for v in r['common'] for e in v['exact_received'])),
        key=lambda r:r['new']-r['stock'])
    loss=min(P[1::2],key=lambda r:r['new']-r['stock'])
    return [(P.index(save),'largest second-receive save observed on same incoming'),
            (P.index(loss),'largest lost lateral continuation')]


def receive(point):
    return [dict(leg=p['leg'],arrival=None if p['near_bounce'] is None else
                 S.V.T.origin.arrival(point['events'],p),bounce=p['near_bounce'],
                 actual_contact=p['near_contact'],legal=p['near_landed'])
            for p in point['placements']['delivered']]


def run(core):
    os.sched_setaffinity(0,{core});P=G.seal();cases=assigned()
    ready=_read(S.C.NEAR.source.PLAN)['ready']
    pins=dict(assignment=cases, fresh_report_sha256=_hash(R.RESULT),source_sha256={
              str(f):_hash(f) for i,_ in cases for f in (S.dest(i,'stock'),G.path(i))})
    pins['assignment']=[list(x) for x in cases]
    result=_read(OUT) if OUT.exists() else dict(pins=pins,rows=[],complete=False)
    if result['pins']!=pins:
        raise ValueError('Different signed replay witness assignments')
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for i,label in cases:
            for role,f in [('stock',S.dest(i,'stock')),('learned',G.path(i))]:
                if any(r['index']==i and r['role']==role for r in result['rows']):
                    continue
                d=_read(f);S.match.verify_stream(d,P,i)
                count=0;proofs=[]
                for q in d['points']:
                    g=W.replay_point(a,cad,q,role)
                    if not g['clearance']['clear']:
                        raise ValueError(f'Actual signed movement failed clearance for {i}/{role}')
                    outcome=W.validate_record(g,q,count);count=outcome['closing']
                    g.update(receipts=receive(q));proofs.append(g)
                if d['returns']!=count:raise ValueError('Streak score differs from signed-only replay')
                result['rows'].append(dict(index=i,id=P['assessment'][i]['id'],role=role,returns=count,
                                           purpose=label,points=proofs))
                _write(OUT,result)
                print('TT541 signed',P['assessment'][i]['id'],role,count,flush=True)
    def compare(index,leg):
        a,b=[next(r for r in result['rows'] if r['index']==index and r['role']==role) for role in ('stock','learned')]
        x,y=[j['points'][0]['receipts'][leg] for j in (a,b)]
        return dict(id=a['id'],leg=leg,identical=bool(x['arrival'] and x['arrival']==y['arrival']),
                    legal=[x['legal'],y['legal']],returns=[a['returns'],b['returns']])
    positive=compare(cases[0][0],1)
    if not positive['identical'] or positive['legal']!=[False,True]:
        raise ValueError('Same-ball actual second receive rescue did not replay')
    result.update(complete=True,signed_only=True,verified_second_receive=positive,
                  matched_first_receive_lateral_loss=compare(cases[1][0],0))
    _write(OUT,result)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=3)
    run(p.parse_args().core)

"""Reconstruct TT595 from public credit and verify precise physical changed-choice claims."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt595_live_course as T, tt592_live_audit as old
from . import tt462_streak_witness as W
from .tt4_transfer_trial import _hash,_read,_write

AUDIT=T.ROOT/'native-learning-audit.json'
SIGNED=T.ROOT/'signed-held-witness.json.gz'


def paired(baseline,pupil,role):
    rows=[]
    for a,b in zip(baseline['points'],pupil['points']):
        if any(a[k]!=b[k]for k in ('card','shot','opening_count')):break
        for c,d in zip(a['visits'],b['visits']):
            t=d['t']
            if c['t']!=t or a['actions'][:t]!=b['actions'][:t]or c['x']!=d['x']:break
            if c['arm']==d['arm']:continue
            hit=[T.F.A.receipts.pair_result(q,z['before']-q['opening_count'])
                      for q,z in ((a,c),(b,d))]
            if not all(hit)or hit[0]['incoming']!=hit[1]['incoming']:continue
            first=next((i for i,(x,y)in enumerate(zip(a['actions'],b['actions']))if x!=y),None)
            rows.append(dict(point=b['point_index'],clock=t,receipt=hit[0]['incoming'],role=role,
                 i=pupil['i'],closing=pupil['i']>=T.PRACTICE,raw=b['card']['id'],
                 played=[c['arm'],d['arm']],explore=[c['choice']['explore'],d['choice']['explore']],
                 legal=[q['legal']for q in hit],answered=[q['powered']for q in hit],
                 first_changed_signed_clock=first,signed_material=[c['motion'],d['motion']],
                 following=[q['next_legal']for q in hit],total=[baseline['returns'],pupil['returns']]))
        if a['actions']!=b['actions']or a['events']!=b['events']:break
    return rows


def audit():
    p=T.check();b=_read(T.BANK);score=_read(T.REPORT)
    initial=T.F.Readout(b,updates=False);active=T.F.Readout(b)
    hist=[];pairs=[];eligible={};changed=[];within=[];whole=0
    for i in range(T.N):
        modes=(*T.ROLES,'stock')if i>=T.PRACTICE else T.ROLES
        q={m:_read(T.destination('live',i,m))for m in modes}
        seq=old.earliest_referee_prefix(q['carry'])
        if any(old.earliest_referee_prefix(a)!=seq for a in q.values()):
            raise ValueError('Live role altered the exact first credited opening prefix')
        whole+=1
        matches=[]
        for role,a in q.items():
            lists=[T.audit_labels(x)for x in a['points']]
            eligible.setdefault(role,[0,0])
            for n,d in lists:eligible[role][0]+=n;eligible[role][1]+=d
            if role=='carry':continue
            h=paired(a,q['carry'],role)
            for y in h:y['source']=[str(T.destination('live',i,v))for v in (role,'carry')]
            matches+=h
        for point in q['carry']['points']:
            at_point_start=active.clone(updates=False)
            transactions=point['feedback'];ix=0
            for v in point['visits']:
                t=v['t']
                while ix<len(transactions) and transactions[ix]['at']<t:
                    e=transactions[ix];active.ingest(e);hist.append(e);ix+=1
                if v['x'] is None or v['choice']['explore']:continue
                f=v['x']
                own=active.decision(f,False,0.)[0];prior=initial.decision(f,False,0.)[0]
                if own!=v['arm']:raise ValueError('Public record cannot reconstruct the actual active choice')
                if own!=prior:changed.append(dict(i=i,point=point['point_index'],t=t,from_initial=prior,actual=own))
                without=at_point_start.decision(f,False,0.)[0]
                if without!=own:
                    u=dict(i=i,point=point['point_index'],clock=t,would_be=without,actual=own,
                           paid=v['legal'],issued_update_count=ix)
                    within.append(u)
                for k in matches:
                    if k['point']!=point['point_index']or k['clock']!=t:continue
                    k.update(prior_arm=prior,history_changed=own!=prior,
                             point_updates_changed_choice=own!=without)
                    if own==prior or k['legal']!=[False,True]:continue
                    nofail=T.F.Readout(b)
                    for e in hist:
                        if not(e['channel']in ('legal','next')and e['value']==0.):nofail.ingest(e)
                    k['drops_earlier_misses']=nofail.decision(f,False,0.)[0]
                    k['earlier_misses_required']=k['drops_earlier_misses']!=own
            for e in transactions[ix:]:
                active.ingest(e);hist.append(e)
            if active.stamp()!=point['readout_after']:
                raise ValueError('Saved model is not the event-order public reconstruction')
        pairs+=matches
    last=_read(T.ROOT/'last-carried.json')
    assert active.stamp()==last['stamp']and hist==last['history']
    for i,c in enumerate(p['old']):
        z=_read(Path(c['stocks']['tape']));seq=old.earliest_referee_prefix(z)
        for r in ('carry','frozen'):
            a=_read(T.destination('older',i,r))
            for q in a['points']:T.audit_labels(q)
            assert old.earliest_referee_prefix(a)==seq
    true=[q for q in pairs if q.get('history_changed')and q['legal']==[False,True]and not q['explore'][1]]
    width=np.asarray([c['exposure']for c in p['decks']['closing']['assessment']])
    rng=np.random.default_rng(T.F.SEED+91)
    ix=np.concatenate([rng.choice(np.nonzero(width==w)[0],size=(20000,int(sum(width==w))))for w in ('compact','lateral')],axis=1)
    a=np.asarray(score['closing']['carry']['scores'])[ix]
    ci={}
    for r,k in score['closing'].items():
        if r=='carry':continue
        x=np.asarray(k['scores'])[ix]
        ci[r]=dict(score_mean=np.quantile(np.mean(a-x,axis=1),[.025,.975]).tolist(),
                   median=np.quantile(np.median(a,axis=1)-np.median(x,axis=1),[.025,.975]).tolist())
    result=dict(protocol=_hash(T.PLAN),opening_prefixes=whole,exact_old_openings=len(p['old']),actual_public_labels=eligible,
          every_end_exact=True,in_point_model_changes=changed,changed_noexplore_closing=sum(x['i']>=T.PRACTICE for x in changed),
          changed_due_to_same_point_public_updates=within,
          actual_matched_choice_points=pairs,earlier_earned_experience_paid=true,closing_ci=ci)
    _write(AUDIT,result)
    print('TT595 actual public labels',eligible,'matched no-exploration acquired pays',[(v['i'],v['raw'],v['role'],v['closing'],v.get('earlier_misses_required'))for v in true],flush=True)
    return result


def sign(core):
    os.sched_setaffinity(0,{core})
    a=audit()
    q=[v for v in a['actual_matched_choice_points']if v['role']in ('reset','frozen')and not v['explore'][1]]
    if not q:return
    best=max(q,key=lambda v:(v['closing']and v.get('earlier_misses_required',False),
          v['closing']and v.get('history_changed',False)and v['legal']==[False,True],
          v.get('history_changed',False)and v['legal']==[False,True],abs(v['total'][1]-v['total'][0])))
    S=T.F.S;ready=_read(S.C.NEAR.source.PLAN)['ready']
    data=[]
    with (S.C.speed.fast_court(),W.court(ready)as (arena,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.F.A.DRAW)):
        for role,s in zip((best['role'],'carry'),best['source'],strict=True):
            path=Path(s);q=_read(path);count=0;v=[]
            for point in q['points']:
                pp=W.replay_point(arena,cad,point,role)
                if not pp['clearance']['clear']:raise ValueError('Failed independent articulated body clearance')
                count=W.validate_record(pp,point,count)['closing'];v.append(pp)
            assert count==q['returns']and q['complete']
            data.append(dict(role=role,source=str(path),sha256=_hash(path),returns=count,physical=v))
    _write(SIGNED,dict(protocol=_hash(T.PLAN),exact_same_physical_choice=best,signed=data,near_actor=False,camera=False))
    print('TT595 independently signed',best['raw'],best['legal'],best['total'],best['closing'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('mode',choices=('audit','sign'));p.add_argument('--core',type=int,default=2);a=p.parse_args()
    if a.mode=='audit':audit()
    else:sign(a.core)

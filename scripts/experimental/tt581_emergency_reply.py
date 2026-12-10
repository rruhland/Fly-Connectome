"""Bounded extra physical far reply after TT478's final ordinary failure.

This is an opt-in opponent diagnostic. The near public motor and all historical
TT478 sources stay unchanged. Native state is confined to the existing far
physical planner, as in the qualified benchmark opponent.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np
import mujoco

from . import tt478_short_footwork as base,tt467_defensive_reply as emergency
from . import tt573_motor_practice as prior,tt573_policy as near,tt571_consolidation as game
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt581_emergency_reply');PLAN=ROOT/'protocol.json';SEED=5810419
ORIGINAL=base.enabled
PANELS=(('TT556','tt556_relative_replication','fresh','learned'),
        ('TT565','tt565_committed_course','train','tt553'),('TT568','tt568_full_streaks','fresh','tt553'),
        ('TT571','tt571_actuated_course','frozen-fresh','tt553'),('TT573','tt573_new_motor_effects/whole','fresh','tt553'))


def paid(q):
    out=[]
    for k,r in enumerate(rally_outcomes(q['events'])):
        if not r['legal']:continue
        d=q['placements']['delivered'][k];hit=d['near_contact']
        e=next(e for e in q['events']if e['kind']=='legal_return'and e['side']==1 and e['time']>=hit['time'])
        net=any(e0['kind']=='net'and hit['time']<=e0['time']<=e['time']for e0 in q['events'])
        far=[x for x in q['events']if x['kind']=='contact'and x['side']==-1 and x['time']>hit['time']]
        out.append(dict(leg=k,powered=r['powered'],near_award=e,near_touch=hit,net=net,
                        far_contact_after=far[0]if far else None))
    return out


def seal():
    if PLAN.exists():return check()
    misses=[];catalog=[];denom=answered=0
    for panel,directory,prefix,role in PANELS:
        for i in range(24):
            path=Path('artifacts')/directory/f'{prefix}-{i:02}-{role}.json.gz';z=_read(path)
            if not z['complete']:raise ValueError('Reference sample must be complete')
            for j,q in enumerate(z['points']):
                paid0=paid(q);denom+=len(paid0);answered+=sum(a['powered']for a in paid0)
                c=dict(id=q['card']['id'],panel=panel,source=str(path),point=j,width=q['card']['exposure'])
                catalog.append(dict(c,paid=len(paid0),all_powered=all(a['powered']for a in paid0),
                    net_powered=any(a['net']and a['powered']for a in paid0)))
                misses.extend(dict(c,**a)for a in paid0 if not a['powered'])
    if (answered,denom,len(misses))!=(624,635,11):raise ValueError('Five source cohorts no longer match prior denominator')
    focus=[dict(c,group='diagnostic_miss')for c in misses[:8]]
    held=[dict(c,group='reserved_known_miss')for c in misses[8:]]
    controls=[];used={c['id']for c in misses}
    for width in ('compact','lateral'):
        pool=[c for c in catalog if c['width']==width and c['all_powered']and 4<=c['paid']<=12 and c['id']not in used]
        for route in ('net','ordinary'):
            options=[c for c in pool if c['net_powered']==(route=='net')and c['id']not in used]
            if not options:options=[c for c in pool if c['id']not in used]
            if not options:raise ValueError('Missing actual paid physical protection')
            c=min(options,key=lambda c:digest_json([SEED,'protect',route,c['id']]))
            controls.append(dict(c,group='protected_'+route));used.add(c['id'])
    for i,c in enumerate(focus+controls+held):c['index']=i
    files=[Path(__file__),Path(base.__file__),Path(base.base.__file__),Path(emergency.__file__),
        prior.A.skill.P.TRAIN,prior.A.S.V.CAM_CHECKPOINT,
        *[Path(c['source'])for c in focus+controls+held]]
    ROOT.mkdir(exist_ok=True)
    p=dict(schema='tt581-one-certified-emergency-after-final-tt478-failure-v1',seed=SEED,
        diagnosis=dict(legal_arm=denom,physically_answered=answered,misses=misses),
        development=focus+controls,reserved_known=held,pins={str(f):_hash(f)for f in files},
        mechanism='LeaveTT478ordinaryandshortfootworkunchanged. At most one extraTT467defensivechoose '
            'after a newly failedfinal ordinary stage3, only with no committedstroke, a currentlyoutward '
            'earned-armball and no activeTT478shortfootworkroute. Initialfeedsineligible. Same current '
            'farbody, finiteblade, mass/force/speed, real approachcollision, legalbounce and timedfinite '
            'nearpatch certificate. No changednearcontroller, syntheticball, targetlottery or forcedcontact.',
        provenance='This reusesTT467emergencysearch, whose oldTT469short-faultpopulation showedzero '
            'earned-answer gains. The new bounded question is compositionafterTT478on currentTT553 '
            'ordinary/deep/edge residuals, not an inventednewsearchalgorithm or a populationclaim.',
        bounds='First8alreadyknownmisses +4protectedactualordinary/netpoints, one nearTT553 point each. '
            'One exact unchangedclosedloop sentinel before candidate. Baselinesreusecompleted actual '
            'sources. No gain/radius/target/actuator sweeps. Only>=2exactnewpoweredanswers, no matched '
            'lostoldanswer and protectedreturnagreement can open the remaining3knowncases and any '
            'separatelyprospectivereliabilitypanel. Otherwise stop the physicalpass.',
        scope='Nativephysicalstate is restrictedto benchmarkfaropponent, as alreadydeclaredbyTT478. '
            'Nearpolicyuses original30Hzstereo/60Hzencoders and signedoutputs. Candidateis optinworker '
            'only; neither qualifiedTT478source nor anyongoinglearnercomparisonischanged.')
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'Changed frozen TT581 component:{f}')
    return p


@contextmanager
def enabled(audit):
    used=set();stock=[]
    with ORIGINAL(stock):
        previous=base.Native.advance
        def advance(p):
            n=len(p.reports);start=len(stock);previous(p);audit.extend(stock[start:])
            a=p.arena
            if(p.stroke is not None or len(p.requests)<2 or p.reception!=a.contacts or
               a._last_hitter!=1 or a.velocity[1]<=.32 or not any(r.get('stage')==3 for r in p.reports[n:])):return
            key=(id(p),a.launches,p.reception)
            if key in used:return
            leg=len(p.requests)-1
            if any(r.get('mode')=='footwork_start'and r.get('leg')==leg for r in stock):return
            used.add(key);t=process_time()
            work=[]
            for obj in (p.flight,p.impact):
                saved=mujoco.MjData(obj.model);mujoco.mj_copyData(saved,obj.model,obj.data)
                work.append((obj,saved))
            note=emergency.choose(p)
            if not note['accepted']:
                for obj,saved in work:mujoco.mj_copyData(obj.data,obj.model,saved)
            audit.append(dict(note,mode='tt581_final_emergency',cpu_s=process_time()-t,
                              failed_search_workspace_restored=not note['accepted']))
        with patch.object(base.Native,'advance',advance):yield


def source(c):return _read(Path(c['source']))['points'][c['point']]


def matched(before,after):
    old=paid(before);new={v['leg']:v for v in paid(after)};out=[]
    for x in old:
        y=new.get(x['leg'])
        if y is None:continue
        t=x['near_award']['time'];clock=ceil(t*60.-1e-7)
        prefix=lambda q:[e for e in q['events']if e['time']<=t+1e-9]
        exact=(x['near_award']==y['near_award']and prefix(before)==prefix(after)
               and before['actions'][:clock]==after['actions'][:clock])
        out.append(dict(leg=x['leg'],exact=exact,old_answer=x['powered'],new_answer=y['powered']))
    return out


def run():
    p=check();os.sched_setaffinity(0,{1});prior.A.S.C.worker([1]);cpu,wall=process_time(),perf_counter()
    sentinel=p['development'][0];old=source(sentinel);f=ROOT/'stock-sentinel.json.gz'
    if not f.exists():
        q=game.episode(old['card'],old['shot'],old['point_index'],old['opening_count'],near.Player(None))
        fields=('actions','events','placements','counted_times','terminal')
        same={k:digest_json(q[k])==digest_json(old[k])for k in fields}
        if not all(same.values()):raise ValueError(f'OrdinaryTT553source no longerexact:{same}')
        _write(f,dict(protocol=_hash(PLAN),match=same,record=q))
    for c in p['development']:
        f=ROOT/f"development-{c['index']:02}.json.gz"
        if f.exists():continue
        old=source(c);log=[]
        # live.point enters base.enabled; replace that worker-local entry only.
        with patch.object(base,'enabled',lambda ignored:enabled(log)):
            q=game.episode(old['card'],old['shot'],old['point_index'],old['opening_count'],near.Player(None))
        physical=prior.A.S.M.WORLD[0][0].partner
        z=dict(protocol=_hash(PLAN),case=c,point=q,audit=log,matched=matched(old,q),
            unchanged={k:digest_json(old[k])==digest_json(q[k])for k in ('actions','events','placements')},
            maximum_far_speed=physical.max_speed,maximum_far_force=physical.max_force)
        _write(f,z)
        print('TT581 ACTUAL',c['index'],c['id'],c['group'],
            [(a.get('accepted'),a.get('windows'),a.get('native_contact_and_forward'),a.get('certified_reachable'))
             for a in log if a['mode']=='tt581_final_emergency'],z['matched'],flush=True)
    _write(ROOT/'clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','run'));q=a.parse_args()
    if q.task=='seal':
        p=seal();print(_hash(PLAN),[(c['id'],c['group'])for c in p['development']],flush=True)
    else:run()

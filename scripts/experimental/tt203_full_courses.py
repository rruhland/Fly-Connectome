"""Verify the earned optical-progress stroke and test whole fresh physical points."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import tt203_effect_learning as study
from . import tt199_joint_feedback as t
from . import tt199_native_search as parent
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt37_opponent_audit import CourtClearance,contact_observer,guarded,verify_clearance
from .tt40_long_low import same_trace
from .tt54_training_speedups import enabled
from .tt154_actuator_curriculum import physical_contacts

ROOT=study.ROOT; PLAN=ROOT/'whole.protocol.json'; PROOF=ROOT/'independent-native.json'; OUT=ROOT/'whole.json.gz'
MP,COURSE=t.MP,t.COURSE


def seal():
    p=t.checked();r=_read(study.OUT)
    if not r['complete'] or not r['qualifies_for_full']:raise ValueError('No real unique answered matched correction')
    refs=(t.PLAN,study.PLAN,study.FIT,study.OUT,Path(__file__))
    d=dict(schema='tt203-frozen-independent-full-ordinary-pairs-1',sources={str(p):_hash(p) for p in refs},
        cards=p['held_full'],scope='Whole otherwise ordinary complete native games against unchanged continuously random reactive opponent. All six release-disjoint new opening and opponent seeds already fixed in the parent protocol before signed-policy outcomes. Compare signed optical-progress feedback with literal sparse return-reward-only zero, same frozen starting motor bank, standard 30Hz RGB and 60 Hz limits. No practice camera, time-window schedule, special case, transcribed motor path, training, checkpoint drift, cold reset, or modified judge inside games. All assigned naturally ended/fixed-cap outcomes count. Independent witnessed score and full original CAD needed for any benchmark record.',
        external_gate='Expansion beyond this pilot needs at least three paired improvements, gains outnumber losses and sum >=6 genuine own returns before a new approval. A single longer rally or favorable first-outgoing variation is not reusable generalization.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    _write(PLAN,d)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['sources'].items()):raise ValueError('Changed whole protocol source')
    return p


def proof():
    p=checked();x=_read(study.OUT);src=_read(t.SOURCE);rows=[]
    target=set(x['signed_unique_answered'])
    focus=[r for r in x['rows'] if r['case']['id'] in target or
           (r['case']['role']=='paid low wing' and r['arms']['zero']['paid'] and not r['arms']['shuffled']['paid'])]
    with enabled(cameras=False),MP.centered(src['ready']):
        a=MP.arena(width=64,height=48);cad=MP.arena(width=64,height=48,detail='cad');cl=CourtClearance(cad.model,articulated=True)
        try:
            for r in focus:
                c=r['card'];src_row=src['rows'][r['case']['index']]
                for name,v in r['arms'].items():
                    a.launch(src_row['shot'],card=c);a.partner.reset(seed=c['seed']);guarded(a,cl)
                    hits=[];patches=[]
                    with contact_observer(a,hits),physical_contacts(a,patches):
                        for u in v['actions']:a.exchange(u,MP.FAR_COMMAND)
                    if digest_json(a.events)!=digest_json(v['events']) or digest_json(a.point_placements())!=digest_json(v['placements']):
                        raise ValueError('Native exact score or opponent proof mismatch')
                    verify_clearance(a);C=a.clearance_result();offer=v['placements']['delivered'][0];contact=offer['near_contact']
                    p0=next((e for e in patches if e['side']==1 and contact and abs(e['time_s']-contact['time'])<1.e-7),None)
                    end=next((e for e in v['events'] if e['kind']=='legal_return' and e.get('side')==1 and contact and e['time']>contact['time']),None)
                    if v['paid'] and end is None:raise ValueError('Claimed actual payment lacks real native score')
                    rows.append(dict(id=c['id'],arm=name,paid=v['paid'],answered=v['answered'],CAD=C,actuator=v.get('first_different_action'),
                                  patch=p0,far_landing=None if end is None else end['ball'],events_sha256=digest_json(a.events),solver_racket_contacts=hits))
                    print('TT203 independent',c['id'],name,v['paid'],v['answered'],None if p0 is None else p0['radial_m'],C['penetration_samples'],flush=True)
        finally:cad.close();a.close()
    allowed=bool(any(r['id'] in target and r['arm']=='signed' and r['paid'] and r['answered'] for r in rows) and not any(r['CAD']['penetration_samples'] for r in rows))
    _write(PROOF,dict(protocol=_hash(PLAN),short=_hash(study.OUT),rows=rows,opens_whole=allowed))


def run():
    p=checked();d=_read(study.FIT);q=_read(PROOF)
    if q['protocol']!=_hash(PLAN) or not q['opens_whole']:raise ValueError('No verified independent native witness')
    source=_read(t.SOURCE);home=source['ready'];cards=[r['card'] for r in p['cards']]
    out=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),proof=_hash(PROOF),pair_rows=[])
    if out['protocol']!=_hash(PLAN):raise ValueError('Unregistered full replay continuation')
    with enabled(),MP.centered(home),patch.object(t,'Feedback',study.Feedback):
        a=MP.arena();actor,raw,cam,rig=parent.resources(a,home,cards)
        try:
            for i,row in enumerate(p['cards'][len(out['pair_rows']):],len(out['pair_rows'])):
                c=row['card'];game={};order=('ordinary','signed') if i%2==0 else ('signed','ordinary')
                for key in order:
                    actor.theta=np.zeros(t.SHAPE) if key=='ordinary' else np.asarray(d['signed']);start=process_time()
                    take=MP.play(a,cam,rig,*actor.limits,home,c,row['shot'],raw,actor,COURSE.OPTIC,'frozen',240)
                    req=take['placements']['requested']
                    if any(z['draw']!='random' or z['target']!=list(draw(c,j,'random',None)[0]) for j,z in enumerate(req)):
                        raise ValueError('Changed real reactive far paddle law')
                    if take['memory']['after']!=take['memory']['before']:raise ValueError('Whole assessment altered frozen motor bank')
                    take['actual_residual_changes']=[s for s in actor.features_log if s['changed']]
                    take['cpu_s']=process_time()-start;game[key]=take
                x,y=(game[k]['placements']['delivered'] for k in ('ordinary','signed'))
                identical_first=(len(x)>0 and len(y)>0 and same_trace(x[0]['far_contact'],y[0]['far_contact']) and same_trace(x[0]['near_bounce'],y[0]['near_bounce']))
                if bool(x)!=bool(y) or x and not identical_first:raise ValueError('Wholes did not preserve matched common first delivered input')
                out['pair_rows'].append(dict(card=c,first_contact_same=identical_first,arms=game));out['complete']=len(out['pair_rows'])==len(cards)
                _write(OUT,out);print('TT203 full',c['id'],[game[w]['score']['learner'] for w in ('ordinary','signed')],flush=True)
        finally:
            actor.close()
            if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
            cam.close();a.close()
    delta=[r['arms']['signed']['score']['learner']-r['arms']['ordinary']['score']['learner'] for r in out['pair_rows']]
    n=sum(x>0 for x in delta);m=sum(x<0 for x in delta)
    out['paired_delta']=delta;out['advance']=bool(out['complete'] and sum(delta)>=6 and n>=3 and n>m)
    _write(OUT,out);print(delta,'whole decision',out['advance'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','proof','run'));globals()[p.parse_args().stage]()

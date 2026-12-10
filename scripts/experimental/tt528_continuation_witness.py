"""Independently verify the first matched held continuation change and its stock reply."""
from argparse import ArgumentParser
from contextlib import closing
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt528_next_receipt as S,tt528_credit_report as R
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance,guarded,verify_clearance
from .tt_rally_credit import rally_outcomes

OUT=S.ROOT/'held-continuation-proof.json'

def replay(d,receipt,cad):
    x=d['card'];a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    a.launch(d['shot'],card=x);a.partner.reset(seed=x['seed'])
    guarded(a,cad);start=process_time()
    eye=S.MP.Vision(rig,a.control_dt,raw=True);eye.eye=S.MP.LearnedOptics(eye.eye,S.C.NEAR.source.G.COURSE.OPTIC)
    stock=S.C.servo.phase.Player('phased');ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    w=next(q for q in d['windows']if q['receipt']==receipt)
    if w['current_t'] is None or not w['next_received'] or w['next_t'] is None:
        raise ValueError('No real stock-controlled next receipt to certify')
    after=w['current_t']+1;stop=w['next_t'];taken=0
    for t,cmd in enumerate(d['actions']):
        q=a.joints.copy();obs=S.MP.observed(eye,t,camera.capture() if t%2==0 else None,q)
        expected=stock.command(obs,q,ref,stride,lo,hi)
        actual=np.asarray(cmd)
        if after<=t<=stop:
            if not np.array_equal(expected,actual):raise ValueError(f'Actual stock handoff differs from unmodified TT503 at clock {t}')
            taken+=1
        v=a.exchange(actual,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*actual,lo,hi)
        if (v[2] or v[3]) and t+1!=len(d['actions']):raise ValueError('End of signed tape changed')
    events=a.events;placements=a.point_placements()
    if any(digest_json(j)!=digest_json(d[k]) for k,j in [('events',events),('placements',placements)]):
        raise ValueError('Native signed trace differs')
    O=rally_outcomes(events);verify_clearance(a)
    if taken<=0:raise ValueError('Empty stock command comparison')
    return dict(card=x,receipt=receipt,action_controls=len(d['actions']),verified_stock_controls_after_own_legal=taken,
                current=O[receipt-1],following=O[receipt],target_flight=w['incoming'],induced_next_flight=w['next_incoming'],
                actual_events_match=True,actual_placements_match=True,clearance=a.clearance_result(),
                current_pay_clock=w['current_t'],next_settlement_clock=w['next_t'],cpu_s=process_time()-start)

def run(core):
    p=S.seal();r=_read(R.RESULT)
    selected=r['learned_real_following_rescues'][:1]+r['following_losses'][:1]
    if not selected:return None
    S.C.worker([core]);P=[]
    with closing(S.M.C.core.arena(detail='cad')) as cad,patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        reader=CourtClearance(cad.model,articulated=True)
        for case in selected:
            i=next(j for j,row in enumerate(r['rows']) if case in row['common_windows'])
            e=[]
            for role in ('stock','learned'):
                file=S.path('held',role,i);d=_read(file)['points'][case['point']]
                receipt=case['receipt'];v=replay(d,receipt,reader)
                e.append(dict(role=role,source=str(file),source_sha256=_hash(file),**v))
            if e[0]['target_flight']!=e[1]['target_flight']:raise ValueError('Target is no longer an exact physical pair')
            P.append(dict(case=case,proof=e))
            print('TT528 independent held continuation',case['id'],case['following'],flush=True)
    _write(OUT,dict(held_summary=_hash(R.RESULT),policy=_hash(S.MODEL),rows=P,
           witness='The near body is driven only by taped commands. A derivative-free ordinary TT503 observer, calculated on the exact same actual public camera, encoders and accumulated references, certifies unmodified stock issued every action from current own pay through actual following receipt settlement. No near actor drives the replay.'))
    return P

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=2);run(p.parse_args().core)

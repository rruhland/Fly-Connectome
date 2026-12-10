"""Replay the first verified actually learned alternative using signed actions only."""
from argparse import ArgumentParser
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt526_online_return as S,tt462_streak_witness as witness
from .tt37_opponent_audit import guarded,verify_clearance,contact_observer
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

def main(core):
    os.sched_setaffinity(0,{core})
    plan=S.seal();roles=('reset','carried');ids=[];traces=[]
    ready=_read(S.C.NEAR.source.PLAN)['ready']
    with S.C.speed.fast_court(),witness.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',S.M.draw):
        for role in roles:
            path=S.role_file('practice',role);D=_read(path)
            point=next(r for r in D['rows'] if r['id']==6863)['points'][0]
            v=point['choices'][3]
            if v['receipt']!=4 or v['decision']['ticket']!=0:raise ValueError('First learned alternative needs an unforced action choice')
            a.launch(point['shot'],card=point['card']);a.partner.reset(seed=point['card']['seed']);guarded(a,cad)
            contacts=[];t0=process_time()
            with contact_observer(a,contacts):
                for k,u in enumerate(point['actions']):
                    o=a.exchange(np.asarray(u),S.MP.FAR_COMMAND)
                    if (o[2] or o[3]) and k+1!=len(point['actions']):
                        raise ValueError('Native course ended before replayed last control')
            verify_clearance(a);d=a.point_placements()
            if any(digest_json(l)!=digest_json(r) for l,r in ((a.events,point['events']),(d,point['placements']))):
                raise ValueError('Replayed control tape is not physically exact')
            offer=d['delivered'][3];ids.append(S.old.origin.arrival(a.events,offer))
            laws=rally_outcomes(a.events)
            t=offer['near_contact']['time']
            outgoing=next(e for e in a.events if e['time']>=t and e['kind']=='separation' and e.get('collider')=='learner_racket')
            traces.append(dict(role=role,source=str(path),sha256=_hash(path),points=1,actions=len(point['actions']),events_exact=True,
                native_placements_exact=True,controls_through_far_contact=point['actions'][:offer['far_contact']['step']+1],
                received=ids[-1],official=laws[3],selection=v,actual_native_outgoing_audit=outgoing['velocity'],
                actual_touch=offer['near_contact'],contacts=contacts,clearance=a.clearance_result(),cpu_s=process_time()-t0))
            print('TT526 native independent',role,laws[3]['legal'],laws[3]['powered'],flush=True)
    if ids[0]!=ids[1] or traces[0]['controls_through_far_contact']!=traces[1]['controls_through_far_contact']:
        raise ValueError('Exact shared prior physical stroke did not reproduce')
    _write(S.ROOT/'native-learning-proof.json',dict(protocol=_hash(S.PLAN),id=6863,receive=4,roles=traces,
        signed_near_command_only=True,no_near_pupil_or_teacher=True,
        provenance='Retrospective first action difference that actually rescued the identical physically reached arrival against equal-initialization reset (already assigned practice); not a new held case.'))

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=2);main(p.parse_args().core)

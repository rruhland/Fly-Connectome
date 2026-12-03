"""Audit actual predecision parity and physical coverage for the conditional family."""
from collections import Counter
from math import comb

import numpy as np

from . import tt438_ninth_ball_family as t
from .tt4_transfer_trial import _hash, _read, _write


def report():
    p=t.seal();main=_read(t.ROOT/'results.json'); practice=_read(t.ACQ)['rows'];s={k:_read(t.ROOT/f'held-{k}.json.gz')['rows'] for k in t.ROLES}
    proof=[];line=[];body=[];keys=[];options=len(p['menu'])-1
    for r0,r1,r2 in zip(*(s[k] for k in t.ROLES),strict=True):
        g=(r0,r1,r2);coupled=[];ninth=next((a for a in r0['placements']['delivered'] if a['leg']==t.LEG),None)
        if ninth and ninth['receive_line']:
            l=ninth['receive_line'];line.append([l['xyz'][0],l['xyz'][2],*l['velocity']])
        first=r0['choices'][0] if r0['choices'] else None
        if first:body.append(first['q'][:5]);keys.append(first['key'])
        for r in g[1:]:
            c=r['choices'][0] if r['choices'] else None
            if bool(first)!=bool(c) or (c and any(c[k]!=first[k] for k in ('tick','key','camera','q','ref'))):
                raise ValueError('First causal ninth-key differed before any selected action')
            stop=c['tick']-t.CUT if c else min(len(r0['actions']),len(r['actions']))
            if r['actions'][:stop]!=r0['actions'][:stop]:raise ValueError('Earlier commands changed before local ninth selection')
            writes=[v for v in r['choices'] if v['action']]
            touch=next((z['near_contact'] for z in r['placements']['delivered'] if z['leg']==t.LEG),None)
            dep=next((a for a in r['events'] if touch and a['kind']=='separation' and a['collider']=='learner_racket' and a['time']>=touch['time']),None)
            coupled.append(dict(same_actual_commands_before_public_cue=True,shared_causal_clock=c['tick'] if c else None,
                               first_choice=c['action'] if c else None,all_changed_choices=len(writes),actual_touch=touch,
                               actual_outward_velocity=dep['velocity'] if dep else None))
        proof.append(dict(trial=r0['invitation']['trial'],original_receipt_grade=[r0['paid'],r0['power']],pair=coupled))
    # A random ordering of the *same* already measured proposed controls, not speculative new contacts.
    expected={k:0. for k in (1,2,options)};eligible=0;true_acq=[]
    for r in practice:
        y=r['lesson']['grades'];good=sum(bool(v and v['power']) for v in y[1:]);attempt=bool(y[0] and not y[0]['power']);eligible+=attempt
        if attempt:
            for k in expected:
                expected[k]+=1.-(comb(options-good,k) if options-good>=k else 0)/comb(options,k)
        true_acq.append(dict(trial=r['invitation']['trial'],paid_and_answered=[(v['paid'],v['power']) if v else None for v in y],
            attained_camera=r['scout']['camera'] if r['scout'] else None, body_q=r['scout']['q'] if r['scout'] else None))
    qd=np.asarray(body);kd=np.asarray(keys)
    diam=lambda x:float(np.max(np.linalg.norm(x[:,None]-x[None,:],axis=-1))) if len(x) else None
    o=dict(main=_hash(t.ROOT/'results.json'),same_actual_body_and_commands=proof,acquisition=true_acq,
        held_first_incoming_lines_min_max=np.array([np.min(line,axis=0),np.max(line,axis=0)]).tolist() if line else None,
        held_first_reached_body_pose_l2_diameter_rad=diam(qd),held_first_public_key_l2_diameter=diam(kd),
        conditional_proposal_cost_same_library=dict(expected_uniform_order_new_powered=expected,actual_delivered_not_answered=eligible,
                                                 chronological_cold_warm=main['early_acquisition_cost']))
    _write(t.ROOT/'physical-receipts.json',o)
    print('TT438 physical spread',o['held_first_incoming_lines_min_max'],'q diameter',o['held_first_reached_body_pose_l2_diameter_rad'],
          'proposal',o['conditional_proposal_cost_same_library'],flush=True)


if __name__=='__main__':report()

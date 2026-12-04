"""Independent action-only native and CAD witness for a trained full-streak extension."""
from argparse import ArgumentParser
from math import ceil
import os

from . import tt482_response_course as c, tt482_response_search as s
from . import tt462_streak_witness as native
from .tt435_effect_report import pair
from .tt475_effect_report import actual_departure
from .tt4_transfer_trial import _hash,_read,_write


OUT=c.ROOT/'independent-witness.json'


def exact_prefix(old,new):
    detail=pair([old],[new])['rows'][0];Z=detail['same_receipts'];
    pay=[q for q in Z if q['paid']==[False,True]]
    before=[]
    for q in Z:
        b,a=[r['placements']['delivered'][q['leg']]['far_contact'] for r in (old,new)]
        n=int(ceil(min(a['time'],b['time'])/c.M.MP.DT-1.e-8))
        if old['actions'][:n]!=new['actions'][:n]:raise ValueError('Matched receipt preceding joint acts differ')
        before.append(dict(**q,prior_control_clocks=n))
    a0,b0=[r['placements']['delivered'] for r in (old,new)];j=0
    while j<min(len(a0),len(b0)) and c.base.raw_policy.prior.arrival(old['events'],a0[j])==c.base.raw_policy.prior.arrival(new['events'],b0[j]):j+=1
    E=dict(id=old['id'],checked_paired_receipts=before,exact_new_legal=pay,first_act_change=detail['first_changed'],
           matched_flight_prefix=j,original_departure=actual_departure(old,0),learned_departure=actual_departure(new,0))
    if j<min(len(a0),len(b0)):E['first_new_ball']=[r[j]['receive_line'] for r in (a0,b0)]
    return E


def run(ident=12850):
    src=_read(s.HELD);d=_read(s.REPORT)
    if src['model']!=_hash(s.MODEL) or len(src['rows'])!=c.N['held']*2:raise ValueError('Need all independently assigned outcomes')
    link={r['role']:r for r in src['rows'] if r['id']==ident};
    if set(link)!=set(('base','trained')) or link['trained']['value']<=link['base']['value']:raise ValueError('Not a matched learned extension')
    proofs={};ready=_read(c.M.T.b.SOURCE)['ready'];
    with native.court(ready) as (a,clear):
        for key,row in link.items():
            witnesses=[];count=0
            for p in row['points']:
                g=p['game'];w=dict(card=p['card'],shot=p['shot'],actions=g['actions'],events=g['events'],placements=g['placements']);
                with c.rival.enabled([]):proof=native.replay_point(a,clear,w,'tt482-'+key)
                credit=native.update_count(count,proof['stats'])
                if credit!=p['score']:raise ValueError('Independent carried witness changed a score')
                count=credit['peak'];witnesses.append(proof)
            if count!=row['value']:raise ValueError('Witness changed trained measure')
            proofs[key]=witnesses
    desc=exact_prefix(*(link[k]['points'][0]['game'] for k in ('base','trained')))
    result=dict(id=ident,native_scope='All issued controls only; exact event and placement hashes under actual TT478 opponent, no near actor run.',
                physical=_hash(s.HELD),final_score_hash=_hash(s.REPORT),model=_hash(s.MODEL),
                baseline=link['base']['value'],trained=link['trained']['value'],separate_proofs=proofs,causal_comparison=desc,
                all_clear=all(v['clearance']['clear'] for w in proofs.values() for v in w),
                total_cad_samples=sum(v['clearance']['native_steps_and_final'] for w in proofs.values() for v in w))
    dest=OUT if ident==12850 else c.ROOT/f'independent-witness-{ident}.json';_write(dest,result)
    print('TT482 signed native result',ident,result['baseline'],result['trained'],result['all_clear'],result['total_cad_samples'],
          desc['matched_flight_prefix'],desc['exact_new_legal'],flush=True);return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--id',type=int,default=12850);p.add_argument('--core',type=int,default=4);a=p.parse_args()
    os.sched_setaffinity(0,{a.core});run(a.id)

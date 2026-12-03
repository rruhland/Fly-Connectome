"""Audit single real late probes, retained incumbent payments, and whole-game transfer."""
from collections import Counter

import numpy as np

from . import tt451_motor_retention as t
from .tt4_transfer_trial import _hash,_read,_write

RESULT=t.ROOT/'results.json'


def tally(rows):
    points=[]; receipts=[]; states=[]; counts=Counter(); actions=Counter(); end=Counter()
    for r in rows:
        d={o['leg']:o for o in r['placements']['delivered']}
        a,b=(r['score'][x] for x in ('learner','opponent'))
        power=sum(o['near_landed'] and j+1 in d for j,o in d.items())
        points.append([a,b,power]);end[r['terminal']]+=1
        counts['opening_not_delivered']+=0 not in d
        lookup={(j,t.C.mixed.h.arrival(r['events'],o)):dict(paid=bool(o['near_landed']),
            powered=bool(o['near_landed'] and j+1 in d),touched=bool(o['near_contact'])) for j,o in d.items()}
        receipts.append(lookup)
        guide={}
        for v in r['evidence']:
            x=v['decision']; chosen=x['proposal'];old=x['incumbent']
            if not v['credited']:continue
            if v['reward_tick']<v['cue']:raise ValueError('Action was trained with future award')
            if old:
                counts['previously_learned_mode_receipts']+=1
                counts['previously_learned_mode_paid']+=v['legal']
            if x['phase'] is not None and chosen!=old:
                counts['proposals']+=1
                late=v['public_index']>1
                counts['later_proposals']+=late
                eligible=v['peak_actual_change']>t.MOTION
                counts['actual_changed']+=eligible;counts['actual_changed_later']+=eligible and late
                counts['actual_changed_powered']+=eligible and v['powered']
                counts['paid_protected_route']+=bool(not eligible and x.get('retention',{}).get('defended') and v['powered'])
                counts['older_mode_actually_changed']+=bool(old and eligible)
                counts['eligible_retention_decisions']+=x.get('retention') is not None
                counts['retention_approved']+=x.get('retention',{}).get('approved',False)
                counts['retention_declined']+=x.get('retention') is not None and not x['retention']['approved']
                if eligible:
                    if v['first_changed']<x['phase']:raise ValueError('The later action altered the incumbent preparation')
                    actions[t.b.NAMES[old]+'→'+t.b.NAMES[chosen]]+=1
                guide[(v['public_index']-1,v['native_input_audit'])]=dict(eligible=eligible,answered=v['powered'],
                  clock=x['phase'],previous=t.b.NAMES[old],candidate=t.b.NAMES[chosen],retention=x.get('retention'))
        states.append(guide)
    z=np.asarray(points)
    return dict(total=z.sum(axis=0).tolist(),score=points,median=float(np.median(z[:,0])),zero=int(sum(z[:,0]==0)),
                five=int(sum(z[:,0]>=5)),ten=int(sum(z[:,0]>=10)),max=int(max(z[:,0])),counts=dict(counts),modes=dict(actions),
                ends=dict(end),cpu_s=float(sum(r['cpu_s'] for r in rows))),receipts,states


def compare(s0,s1,tapes,score,keys,gated):
    changes=[];matched=0;openings=0;guard=[]
    gap=np.array(score[s1]['score'])[:,0]-np.array(score[s0]['score'])[:,0]
    for r1,a,b,info in zip(tapes[s1],keys[s0],keys[s1],gated[s1],strict=True):
        for k in sorted(a.keys()&b.keys()):
            matched+=1;openings+=k[0]==0
            p,q=a[k],b[k]
            if p!=q:
                changes.append(dict(id=r1['id'],leg=k[0],arrival=k[1],before=p,after=q,decision=info.get(k)))
            if k in info:
                o=info[k]
                if o['retention'] and not o['retention']['approved'] and o['retention']['defended']:
                    guard.append(dict(id=r1['id'],leg=k[0],actual_baseline=p,actual_candidate=q,reason=o['retention']))
    rng=np.random.default_rng(t.SEED+7);boot=np.mean(rng.choice(gap,(10000,len(gap))),axis=1)
    return dict(exact_arrivals=matched,exact_openings=openings,exact_changes=changes,
                defenses_on_exact_arrivals=guard,mean=float(np.mean(gap)),longer=int(sum(gap>0)),shorter=int(sum(gap<0)),
                equal=int(sum(gap==0)),pair_delta=gap.tolist(),ci95=np.quantile(boot,[.025,.975]).tolist())


def run():
    p=t.seal(); bank=t.fit(); stage={}
    for s,n in t.ROLES.items():
        out={}; K={}; X={}; T={}
        for role in n:
            f=t.path(s,role);p0=_read(f)
            if p0['protocol']!=_hash(t.PLAN) or [z['id'] for z in p0['rows']]!=[q['id'] for q in p['decks'][s]['assessment']]:
                raise ValueError('Incomplete assigned sequence')
            T[role]=p0['rows'];out[role],K[role],X[role]=tally(T[role]);out[role]['tape']=_hash(f)
        stage[s]=dict(roles=out)
        if s=='practice':
            stage[s]['protected_model_training']=dict(pairs=len(bank['pairs']),actual_unselected_bank=len(bank['baseline']),
                  absent=bank['absent'],non_material=len(bank['non_material']),actual_gains=bank['gain'],actual_losses=bank['loss'])
        else:
            stage[s]['paired']={f'{j}_vs_{i}':compare(i,j,T,out,K,X) for i,j in
                                (('incumbent','staged'),('incumbent','protected'),('staged','protected'))}
            for r,x in stage[s]['paired'].items():
                print('TT451',r,'exact changes',[(k['id'],k['leg'],k['before'],k['after']) for k in x['exact_changes']],
                      'whole',(x['longer'],x['shorter'],x['equal']),flush=True)
        print('TT451',s,{r:(o['total'],o['median'],o['zero'],o['five'],o['counts']) for r,o in out.items()},flush=True)
    _write(RESULT,dict(protocol=_hash(t.PLAN),acquired=_hash(t.MEMORY),stages=stage))
    return stage


if __name__=='__main__':run()

"""Verify equal live acquisition and report independent replication and carried gains."""
from collections import Counter

import numpy as np

from . import tt448_checkpoint_continuation as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

RESULT=t.ROOT/'results.json'


def grade(rows):
    stats=Counter();teams=[];exact=[];received=[];end=Counter();roles=Counter()
    for g in rows:
        a=g['score']; roll=g['placements']['delivered'];d={v['leg']:v for v in roll}
        own,far=a['learner'],a['opponent']
        answer=sum(v['near_landed'] and j+1 in d for j,v in d.items())
        teams.append([own,far,answer]);end[g['terminal']]+=1
        stats['no_opening']+=0 not in d
        for v in roll:
            stats['touched_miss']+=not v['near_landed'] and bool(v['near_contact'])
            stats['untouched_miss']+=not v['near_landed'] and not v['near_contact']
        exact.append({(j,t.C.mixed.h.arrival(g['events'],v)):dict(paid=bool(v['near_landed']),
                   powered=bool(v['near_landed'] and j+1 in d),touch=bool(v['near_contact'])) for j,v in d.items()})
        for z in g['evidence']:
            if z['reward_tick']<z['cue']:raise ValueError('Causal reward ordering changed')
            if not z['credited']:continue
            if z['decision']['default'] and z['option']==z['decision']['default']:
                stats['held_previous_nonzero']+=1
                stats['held_previous_nonzero_powered']+=z['powered']
            if z['option']!=z['decision']['default']:
                actual=z['peak_actual_change']>.01
                stats['new_changes']+=actual
                stats['later_new_changes']+=bool(actual and z['public_index']>1)
                stats['new_change_powered']+=bool(actual and z['powered'])
                roles[t.b.NAMES[z['decision']['default']]+'→'+t.b.NAMES[z['option']]]+=1
        received.append(dict(id=g['id'],slots=teams[-1]))
    X=np.asarray(teams)
    return dict(whole=X.sum(axis=0).tolist(),scores=teams,median=float(np.median(X[:,0])),zero=int(sum(X[:,0]==0)),
                five=int(sum(X[:,0]>=5)),ten=int(sum(X[:,0]>=10)),longest=int(max(X[:,0])),
                ended=dict(end),native_checks=dict(stats),actual_transitions=dict(roles),count=len(rows),
                cpu_s=sum(v['cpu_s'] for v in rows),per_point=received),exact


def exact_probe(a,b,c):
    results=[];tally=Counter();not_supported=[]
    for w,e,card in zip(a,b,c,strict=True):
        x,y=w['probe'],e['probe']
        if not card['probe']:
            if x or y or w['actions']!=e['actions'] or digest_json(w['events'])!=digest_json(e['events']):
                raise ValueError('No longer same unchanged checkpoint at course entry')
            tally['allocated_neutral']+=1
            continue
        if bool(x)!=bool(y):raise ValueError('The carry ranking changes acquisition opportunities')
        if x is None:
            not_supported.append(w['id'])
            if w['actions']!=e['actions'] or digest_json(w['events'])!=digest_json(e['events']):
                raise ValueError('No-probe controls do not begin with the same checkpoint')
            continue
        tally['probe']+=1
        if any(x[k]!=y[k] for k in ('clock','public_index','checkpoint','prefix','camera','key','encoders','ref','default')):
            raise ValueError('The changed chamber did not start from the same learned predecessor')
        k=x['public_index']; r=[next(o for o in p['evidence'] if o['public_index']==k) for p in (w,e)]
        if r[0]['native_audit_hash']!=r[1]['native_audit_hash'] or r[0]['credited']!=r[1]['credited']:
            raise ValueError('Physical incoming receipt separated before applying the shared-checkpoint alternative')
        tally['exact_physical_probe']+=r[0]['credited'];tally['probe_incumbent_nonzero']+=bool(x['default'])
        altered=[z['peak_actual_change']>.01 for z in r];tally['both_nontrivial']+=all(altered)
        if x['chosen']==y['chosen']:
            if w['actions']!=e['actions'] or digest_json(w['events'])!=digest_json(e['events']):
                raise ValueError('Identical motor choice from identical learned checkpoint disagrees')
        else:tally['different_alternative']+=1
        results.append(dict(id=card['id'],leg=k-1,checkpoint=x['checkpoint'],receipt=r[0]['native_audit_hash'],
                            incumbent=t.b.NAMES[x['default']],chosen=[t.b.NAMES[z['option']] for z in r],
                            actual_modified=altered,paid=[z['legal'] for z in r],powered=[z['powered'] for z in r]))
    return dict(assignments=len(a),checks=dict(tally),unavailable=not_supported,probes=results)


def compare(base,candidate,keys,score,ids):
    got=[];exact_openings=0;shared=0
    for i,h,z in zip(ids,keys[base],keys[candidate],strict=True):
        for j in sorted(h.keys()&z.keys()):
            exact_openings+=int(j[0]==0);shared+=1
            if h[j]!=z[j]:got.append(dict(id=i,leg=j[0],arrival=j[1],before=h[j],after=z[j]))
    same=np.array(score[candidate]['scores'])[:,0]-np.array(score[base]['scores'])[:,0]
    rng=np.random.default_rng(t.SEED+2);means=rng.choice(same,(10000,len(same))).mean(1)
    return dict(exact_openings=exact_openings,exact_receipts=shared,exact_changes=got,
                paired_delta=same.tolist(),mean_diff=float(same.mean()),release_bootstrap95=np.quantile(means,[.025,.975]).tolist(),
                better=int(sum(same>0.)),worse=int(sum(same<0.)),tie=int(sum(same==0.)))


def protection(original,revised):
    """Audit overrides of the incumbent without giving any outcome to its actor."""
    answered=[(g['id'],q) for g in original for q in g['evidence'] if q['credited'] and q['powered']]
    r=[]
    for a,z in zip(original,revised,strict=True):
        before={(q['public_index'],q['native_audit_hash']):q for q in a['evidence'] if q['credited']}
        for oq in z['evidence']:
            default=oq['decision']['default']
            if not oq['credited'] or default==oq['option'] or oq['peak_actual_change']<=.01:continue
            prior=before.get((oq['public_index'],oq['native_audit_hash']))
            old=[(k,h) for k,h in answered if h['option']==default]
            best=min(((float(np.linalg.norm(np.array(oq['key'])-np.array(h['key']))),k,h) for k,h in old),
                     key=lambda v:v[0],default=None)
            r.append(dict(id=z['id'],leg=oq['public_index']-1,default=t.b.NAMES[default],chosen=t.b.NAMES[oq['option']],
                          legal=oq['legal'],powered=oq['powered'],exact_previous=None if prior is None else
                          dict(paid=prior['legal'],powered=prior['powered'],motor=t.b.NAMES[prior['option']],
                               causal_cue_distance=float(np.linalg.norm(np.array(oq['key'])-np.array(prior['key'])))),
                          nearest_same_mode_powered_receipt=None if best is None else
                          dict(distance=best[0],id=best[1],leg=best[2]['public_index']-1)))
    return r


def run():
    p=t.seal();stage={}
    for kind,roles in t.ROLES.items():
        stats={}; keys={}; logs={};cards=p['decks'][kind]['assessment'];ids=[v['id'] for v in cards]
        for role in roles:
            f=t.path(kind,role);x=_read(f)
            if x['checkpoint']!=_hash(t.ENTRY) or x['protocol']!=_hash(t.PLAN) or [r['id'] for r in x['rows']]!=ids:
                raise ValueError('Incompatible acquired checkpoint or completed point schedule')
            logs[role]=x['rows'];stats[role],keys[role]=grade(x['rows'])
            stats[role]['tape_sha256']=_hash(f)
        stage[kind]=dict(roles=stats)
        if kind=='practice':
            stage[kind]['matched']=exact_probe(logs['carried'],logs['empty'],cards)
            print('TT448 acquired controls',stage[kind]['matched']['checks'],flush=True)
        else:
            if any(r['probe'] for actual in logs.values() for r in actual):raise ValueError('A held role explored')
            stage[kind]['paired']={f'{b}_vs_{a}':compare(a,b,keys,stats,ids) for a,b in
                                   (('g5','previous'),('previous','carried'),('previous','empty'),('empty','carried'))}
            stage[kind]['protected_action_audit']={r:protection(logs['previous'],logs[r]) for r in ('carried','empty')}
            print('TT448 physical held',stage[kind]['paired'],flush=True)
        print('TT448',kind,{r:(v['whole'],v['median'],v['zero'],v['five'],v['native_checks'].get('new_changes',0))
                            for r,v in stats.items()},flush=True)
    _write(RESULT,dict(protocol=_hash(t.PLAN),checkpoint=_hash(t.ENTRY),stage=stage))
    for r in ('carried','empty'):
        fit=t.reload('held',r)
        _write(t.ROOT/f'endpoint-{r}.json.gz',dict(protocol=_hash(t.PLAN),incumbent=_hash(t.ENTRY),
           prior_incumbent_anchor=_hash(t.ANCHOR),actual_practice=_hash(t.path('practice',r)),
           actual_unmodified_references=fit.controls,actual_changed=fit.steps))
    return stage


if __name__=='__main__':run()

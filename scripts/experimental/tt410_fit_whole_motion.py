"""Learn coordinated motor mode and absolute joint targets from physically paid early actions."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from . import tt410_early_whole_motion as t
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash,_read,_write


def nominal_dose(row):
    u=np.asarray(row['actions']); control=row['tt406']['sensor']
    opening=next((z for z in row['placements']['delivered'] if z['leg']==0),None)
    attempts=row['tt406']['attempts']; v=None
    a=None if not attempts else attempts[0]
    if a is not None:
        n=a['tick'];early=[r['tick'] for r in control if r['owner']==n and r['x'] is not None and r['x'][1]>t.DEPTH['late']]
        changed=[j for j in early if np.max(np.abs(u[j]-control[j]['u']))>.03]
        after=control[changed[-1]+1] if changed and changed[-1]+1<len(control) else None
        v=dict(start=n,start_optical_y=a['trigger'][1],actual_pre_late_motion_controls=len(changed),before_late_public_encoder=after and after['q'])
    return dict(score=[row['score']['learner'],row['score']['opponent']],own_opening=bool(opening and opening['near_landed']),
                answered=bool(opening and opening['near_landed'] and any(q['leg']==1 for q in row['placements']['delivered'])),
                opening=None if opening is None else t.L.h.arrival(row['events'],opening),authority=v)


def early_late(e,l,p):
    out=[]
    index={r['shot']['id']:r for r in e['rows']}
    for c,b in zip(p['decks']['late']['assessment'],l['rows'],strict=True):
        i=c['id'];a=index[i];pa,pb=nominal_dose(a),nominal_dose(b)
        n=pa['authority']['start'] if pa['authority'] else len(a['actions'])
        old=np.array(a['actions'][:n]);new=np.array(b['actions'][:n]);err=None if old.shape!=new.shape else float(abs(old-new).max(initial=0.))
        same=pa['opening'] is not None and pa['opening']==pb['opening']
        if same and pa['authority'] is not None and (err is None or err>1e-10):
            raise ValueError('Earlier actual shadow pupil changed before teaching cue')
        # At the late cue, an encoder discrepancy shows physical authority
        # actually propagated rather than simply being permitted sooner.
        qdiff=None
        if pb['authority'] and pb['authority']['start'] < len(a['tt406']['sensor']):
            j=pb['authority']['start']
            qa,qb=(np.asarray(r['tt406']['sensor'][j]['q']) for r in (a,b));qdiff=float(np.linalg.norm(qa-qb))
        out.append(dict(release=i,exact_native_opening=same,early=pa,late=pb,
                        before_early_actual_prefix_max_abs_error=err,actual_joint_difference_rad_at_late_cue=qdiff,
                        earlier_unique_earned_answer=bool(same and pa['answered'] and not pb['answered']),
                        later_unique_earned_answer=bool(same and pb['answered'] and not pa['answered'])))
    return out


def signature(refs):
    a=np.asarray(refs)[:,:5]; t0=np.linspace(0.,1.,len(a))
    w=np.stack([np.interp([.36,.73,1.],t0,a[:,j]-a[0,j]) for j in range(5)],axis=1)
    speed=(a[-1]-a[max(0,len(a)-4)])/min(3,max(1,len(a)-1))
    return np.r_[w.ravel()/.24,speed/.050]


def examples(r,home):
    a=r['tt406']; s=a['sensor']; official=r['placements']['delivered']
    by={x['leg']:x for x in official}; actions=r['actions']; packed=[];graded=[]
    for q in a['attempts']:
        time=q['tick']; j=q['prior']; actual=by.get(j)
        own=bool(actual and actual['near_landed']);answer=own and j+1 in by
        owned=[d for d in s if d['owner']==time]
        changed=next((d['tick'] for d in owned if np.max(abs(np.asarray(actions[d['tick']])-d['u']))>.002),None)
        part=[];taught=[]
        cut=turn_time([(d['tick'],d['x']) for d in s[time:time+37]]) if answer and changed is not None else None
        if cut is not None and changed <= actual['near_contact']['time']/t.DT:
            for d in owned:
                index=d['tick']; x=d['x']; future=s[min(len(s)-1,index+2)]
                if x is None or x[4]>=-.9 or index>cut+.25:continue
                if index*t.DT<actual['far_contact']['time']:continue
                q,ref=np.asarray(d['q']),np.asarray(d['ref'])
                old=s[max(0,index-1)];x0=np.asarray(old['x'] if old['x'] is not None else x)
                key=t.history(np.asarray(x),q,ref,np.asarray(old['q']),x0,home)
                label=np.r_[s[min(len(s)-1,index+1)]['ref'][:5],future['ref'][:5]]
                part.append((index,key,label));taught.append(ref)
        valid=bool(len(part)>=6 and part[-1][0]>=changed)
        if valid:
            u=[r[1] for r in part]; v=[r[2] for r in part]
            encoded=signature([list(x[:5]) for x in taught]+[v[-1][:5].tolist()])
            packed.append(dict(x=u,y=v,mode_target=encoded,release=r['shot']['id'],leg=j))
        graded.append(dict(leg=j,paid=own,powered_answer=answer,actual_movement=changed,teaching_rows=len(part) if valid else 0,
                           actual_contact=actual['near_contact']['ball'] if own else None,public_takeover_clock=time))
    return packed,graded


def fit():
    p=t.seal()
    files={k:t.ROOT/f'{k}-teach.json.gz' for k in ('early','late')}
    rows={k:t.L.h.finished(f,t.N[k]) for k,f in files.items()}
    for k,d in rows.items():
        if d['cards']!=p['decks'][k]['assessment']:
            raise ValueError('Early and late teacher must use original physical cards')
    if t.FIT.exists():
        f=_read(t.FIT)
        if f['protocol_sha256']!=_hash(t.PLAN) or any(_hash(Path(x))!=z for x,z in f['inputs'].items()):
            raise ValueError('Different prepared complete target')
        return f
    groups=[];all_points=[]
    for a in rows['early']['rows']:
        m,e=examples(a,np.array(rows['early']['ready']));groups+=m
        all_points.append(dict(id=a['shot']['id'],score=[a['score']['learner'],a['score']['opponent']],paid_instructions=e))
    moves=[m['mode_target'] for m in groups];n=sum(len(m['x']) for m in groups)
    release_count=len({m['release'] for m in groups})
    actual_early_late=early_late(rows['early'],rows['late'],p)
    advance=bool(len(groups)>=10 and release_count>=6 and n>=t.K)
    modes=None;radius=None
    if advance:
        x0=np.asarray(moves)
        # Algorithmic unsupervised labels derived from entire actually earned
        # movements, never a direction/region chosen by the evaluator.
        _,mode=kmeans2(x0,3,iter=32,minit='++',seed=411045,missing='raise')
        x=np.concatenate([m['x'] for m in groups])
        y=np.concatenate([m['y'] for m in groups])
        ids=np.concatenate([np.full(len(m['x']),m['release']) for m in groups])
        z=np.concatenate([np.full(len(m['x']),c) for m,c in zip(groups,mode,strict=True)])
        d=[]
        for j in np.unique(ids):
            tree=cKDTree(x[ids!=j])
            d.extend(tree.query(x[ids==j],k=1)[0].tolist())
        radius=float(np.clip(np.quantile(d,.80)+.20,1.75,3.25));modes=Counter(str(k) for k in mode)
        np.savez_compressed(t.MODEL,states=x,targets=y,ids=ids,mode=z,support_radius=radius)
    inputs={str(x):_hash(x) for x in (*files.values(),Path(__file__))}
    out=dict(protocol_sha256=_hash(t.PLAN),inputs=inputs,model_sha256=_hash(t.MODEL) if advance else None,
             advance=advance,actual_earlier_vs_later=actual_early_late,
             lesson_rows=all_points,lesson_count=len(groups),number_of_distinct_training_starts=release_count,
             actual_goal_rows=n,mode_counts=modes,support_radius=radius)
    _write(t.FIT,out)
    print('TT410 actual fit',{k:v for k,v in out.items() if k not in ('lesson_rows','actual_earlier_vs_later','inputs')},flush=True)
    print('TT410 early vs late',[(x['release'],x['earlier_unique_earned_answer'],x['later_unique_earned_answer'],
        x['actual_joint_difference_rad_at_late_cue']) for x in actual_early_late],flush=True)
    return out


if __name__=='__main__':fit()

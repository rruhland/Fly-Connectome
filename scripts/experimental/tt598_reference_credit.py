"""Practice-only falsifier for continuation credit standardized to actual neutral next control."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt595_live_course as T, tt595_native_audit as audited
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt598_reference_credit')
PLAN=ROOT/'protocol.json'
REPORT=ROOT/'practice-result.json'
SEED=5984205


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        for f,h in p['pins'].items():
            if _hash(Path(f))!=h:raise ValueError(f'Changed causal support source {f}')
        return p
    ROOT.mkdir(exist_ok=True)
    if not audited.SIGNED.is_file():raise ValueError('TT595 must be independently signed first')
    a=T.check()
    sources=[T.destination('live',i,r)for i in range(T.PRACTICE)for r in ('carry','reset')]
    files=[Path(__file__),T.PLAN,audited.SIGNED,*sources]
    p=dict(kind='tt598-practice-only-reference-neutral-credit',indices=list(range(T.PRACTICE)),
      estimand='For a previously legal issued stroke A and the actual next offered ball it induces, estimate next arm payment under intervening literal TT553 (neutral). This conditions on a real subsequent delivery; a legally won point is positive current credit and supplies no failure or delayed reward. This is not the evolving on-policy score of the actual next action B.',
      assignment='Use the known probability that actual next action is literal neutral, including exploit selecting neutral. The randomized-neutral held fold requires the preassigned explore branch, actual neutral motion and an observable camera cue. Exclude no offered next and do not use closing24 or older retention. Deduplicate identical native trajectories and group release parents in held folds and bootstrap.',
      stop='No native second study if neutral support is poor or the neutral estimate fails to predict actually randomized neutral on unseen releases. For a bounded paired native 2x2 look for predictive value and at least eight genuinely same-current-receipt paid action pairs with contrasted reference and evolving rankings. Report before changing any learner.',
      eps=a['exploration']['learning'],neutral_share=a['exploration']['neutral_given_explore'],
      folds=6,seed=SEED,pins={str(f):_hash(f)for f in files})
    _write(PLAN,p)
    return p


def collect(p):
    docs=T.check();unique={};role_rows=Counter()
    for i in p['indices']:
        launch=docs['decks']['learning']['assessment'][i]['id']
        for role in ('carry','reset'):
            src=T.destination('live',i,role)
            streak=_read(src)
            for j,q in enumerate(streak['points']):
                for a,b in zip(q['visits'],q['visits'][1:]):
                    if not a['legal']:continue
                    if a.get('actual_next')!=b['legal']or a.get('next_arm')!=b['arm']:
                        raise ValueError('Physical subsequent arm label not attached to this legal stroke')
                    decision=b['choice']
                    if b['x']is None or b['forced_neutral']:
                        offer=1.
                    else:
                        offer=p['eps']*p['neutral_share']+(1.-p['eps'])*float(decision['exploit']=='zero')
                    physical=digest_json([i,j,q['card'],q['shot'],a['ordinal'],q['actions'][:b['settled_at']+1]])
                    observation=np.asarray(a['observed'])
                    observed=np.median(observation,axis=0).tolist()if len(observation)>=2 else None
                    cur=dict(i=i,release=launch,point=j,raw=q['card']['id'],first_clock=a['t'],next_clock=b['t'],
                             a=a['arm'],next=b['arm'],pre=a['x'],incoming=b['x'],departure=observed,y=float(b['legal']),
                             current_actuator=a['motion'],next_actuator=b['motion'],physical=physical)
                    random=bool(decision['explore']and b['arm']=='zero'and b['x']is not None)
                    if random and b['motion']!=0:raise ValueError('Randomized literal-neutral action had residual motion')
                    # In the exceptional case that two requested laws yield the
                    # exact same rail-limited signed commands, retain their two
                    # assignments, not two independent physical trajectories.
                    assignment=(physical,a['arm'],b['arm'])
                    if assignment not in unique:unique[assignment]=dict(cur,replicas=[])
                    row=unique[assignment]
                    if any(row[k]!=cur[k]for k in cur):raise ValueError('Duplicate physical timeline has inconsistent public data')
                    row['replicas'].append(dict(role=role,probability=offer,actually_randomized_neutral=random,
                                                 exploiter=decision['exploit'],path=str(src)))
                    role_rows[role]+=1
    rows=list(unique.values())
    for a in rows:
        a['is_random']=any(w['actually_randomized_neutral']for w in a['replicas'])
        a['neutral_weight']=float(np.mean([1./q['probability']for q in a['replicas']]))if a['next']=='zero'else 0.
    return rows,dict(role_rows)


def basis(r,kind):
    pre=np.zeros(8)if r['pre'] is None else np.asarray(r['pre'])
    a=np.array([r['a']==k for k in ['zero','1','2','3','4','5','6']],float)
    core=np.r_[1.,pre,float(r['pre'] is None),a, np.outer(a,pre[:4]).reshape(-1)*.65]
    if kind=='early':return core
    nxt=np.zeros(8)if r['incoming'] is None else np.asarray(r['incoming'])
    out=np.zeros(3)if r['departure']is None else np.tanh((np.asarray(r['departure'])-[0.,3.5,2.8])/[1.,1.2,1.4])
    return np.r_[core,nxt,float(r['incoming'] is None),out,float(r['departure'] is None)]


def stabilize(x,y,w):
    reg=np.eye(x.shape[1])*5.
    reg[0,0]=.035
    q=np.asarray(w,float);q=q/(max(1.e-10,float(np.mean(q[q>0]))))
    return np.linalg.solve(x.T@(x*q[:,None])+reg,x.T@(y*q))


def cv(rows,p):
    g={r['release'] for r in rows}
    folds={x:i%p['folds']for i,x in enumerate(sorted(g,key=lambda x:digest_json([p['seed'],x])))}
    y=np.asarray([a['y']for a in rows])
    w=np.asarray([a['neutral_weight']for a in rows])
    ids=np.asarray([folds[r['release']]for r in rows])
    learned={}
    for kind in ('early','reached'):
        x=np.asarray([basis(a,kind)for a in rows]);a=np.zeros(len(rows));z=a.copy();mu=a.copy()
        for k in range(p['folds']):
            test=ids==k;train=~test
            a[test]=np.clip(x[test]@stabilize(x[train],y[train],np.ones(sum(train))),.02,.98)
            z[test]=np.clip(x[test]@stabilize(x[train],y[train],w[train]),.02,.98)
            mu[test]=float(np.average(y[train],weights=w[train]))
        learned[kind]=(a,z,mu)
    for i,r in enumerate(rows):
        r['forecast']={k:dict(evolving=float(v[0][i]),neutral_reference=float(v[1][i]),
                              neutral_base=float(v[2][i]))for k,v in learned.items()}


def grade(rows,p):
    r=[q for q in rows if q['is_random']]
    parents=sorted({x['release']for x in r});rng=np.random.default_rng(p['seed']+1)
    boot=rng.integers(0,len(parents),size=(7000,len(parents)))if parents else []
    stats={}
    for k in ('early','reached'):
        groups={h:[q for q in r if q['release']==h]for h in parents}
        means={}
        for tag in ('evolving','neutral_reference','neutral_base'):
            err=[(x['forecast'][k][tag]-x['y'])**2 for x in r]
            loss=[-float(np.log(max(.005,x['forecast'][k][tag]if x['y'] else 1.-x['forecast'][k][tag])))for x in r]
            means[tag]=dict(brier=float(np.mean(err))if err else None,logloss=float(np.mean(loss))if loss else None)
        if parents:
            cnt=np.asarray([len(groups[h])for h in parents])
            change=np.asarray([sum((q['forecast'][k]['evolving']-q['y'])**2-
                                  (q['forecast'][k]['neutral_reference']-q['y'])**2 for q in groups[h])for h in parents])
            dist=(change[boot].sum(axis=1)/cnt[boot].sum(axis=1))
            interval=np.quantile(dist,[.025,.975]).tolist()
        else:interval=None
        stats[k]=dict(methods=means,reference_brier_improvement_interval=interval)
    return stats


def rank_examples(rows):
    actual=[]
    for i in range(T.PRACTICE):
        a,b=[_read(T.destination('live',i,k))for k in ('reset','carry')]
        actual.extend(audited.paired(a,b,'reset'))
    lookup={(r['i'],r['point'],r['first_clock'],z['role']):r for r in rows for z in r['replicas']}
    direction=[]
    for q in actual:
        if q['closing']or q['role']!='reset'or q['legal']!=[True,True]:continue
        x=lookup.get((q['i'],q['point'],q['clock'],'reset'))
        y=lookup.get((q['i'],q['point'],q['clock'],'carry'))
        if not x or not y:continue
        d1=y['forecast']['early']['evolving']-x['forecast']['early']['evolving']
        d2=y['forecast']['early']['neutral_reference']-x['forecast']['early']['neutral_reference']
        direction.append(dict(i=q['i'],raw=q['raw'],point=q['point'],clock=q['clock'],
            arms=[x['a'],y['a']],evolving_difference=d1,reference_difference=d2,
            shifts_rank=d1*d2<0.,pronounced=(d1*d2<0. and abs(d2)>=.10 and abs(d1-d2)>=.15)))
    return direction


def run():
    p=seal();rows,raw=collect(p)
    cv(rows,p)
    g=grade(rows,p);comparison=rank_examples(rows)
    n=[z for z in rows if z['next']=='zero'];rnd=[z for z in n if z['is_random']]
    w=np.asarray([v['neutral_weight']for v in n])
    overlap={}
    for k in sorted({z['a']for z in rows}):
        q=[z for z in rows if z['a']==k];u=[z for z in q if z['next']=='zero']
        overlap[k]=dict(all=len(q),neutral=len(u),randomized_neutral=sum(z['is_random']for z in u),
                        parents=len({z['release']for z in u}))
    strong=sum(z['pronounced']for z in comparison)
    e=g['early']['methods']
    improved=e['evolving']['brier']-e['neutral_reference']['brier']
    better_naive=e['neutral_base']['brier']-e['neutral_reference']['brier']
    warrant=(len(rnd)>=40 and len({z['release']for z in rnd})>=24 and improved>=.012
          and better_naive>0 and strong>=8)
    out=dict(protocol=_hash(PLAN),data=dict(physical_unique=len({x['physical']for x in rows}),distinct_assignments=len(rows),raw=raw,neutral=len(n),
      randomized_neutral=len(rnd),neutral_ESS=float(w.sum()**2/(w@w)),randomized_parents=len({z['release']for z in rnd}),
      probabilities=sorted({v['probability']for z in rows for v in z['replicas']}),overlap=overlap),
      forecast=g,practice_rank_crossovers=comparison,pronounced_rank_crossovers=strong,
      warrant_native_2x2=warrant,early_ref_improvement=improved,early_ref_gain_over_naive=better_naive,observations=rows)
    _write(REPORT,out)
    print('TT598 support',out['data'],'forecast',g,'same-ball paired preceding actions',len(comparison),
          'rank changes',sum(q['shifts_rank']for q in comparison),strong,'native 2x2 warranted',warrant,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(__doc__);a.add_argument('mode',choices=('seal','run'));q=a.parse_args()
    if q.mode=='seal':
        p=seal();print('TT598 sealed',_hash(PLAN),len(p['indices']),flush=True)
    else:run()

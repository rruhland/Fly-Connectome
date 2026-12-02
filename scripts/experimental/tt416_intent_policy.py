"""Fit one direct goal-conditioned reference from referee-graded actual departure evidence."""
from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt416_intent_practice as study, tt410_early_whole_motion as history
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash

ROOT=study.ROOT
FIT=ROOT/'fit.json'
MODEL=ROOT/'field.npz'
L,G,MP=study.L,study.G,study.MP
K=28
GOAL_SCALE=np.array([.22,.21,.19,3.])
CONTEXT_SCALE=np.r_[.24,.50,.19,1.15,1.35,1.55,np.full(5,.39),np.full(5,.13)]


def descriptor(actual):
    a,b=actual['crossings']
    if a is None or b is None:return None
    return np.array([b[1],b[2],b[1]-a[1],b[0]-a[0]])


def cue(x,q,ref,home):
    return np.r_[x,q[:5]-home[:5],ref[:5]-q[:5]]/CONTEXT_SCALE


def primitive(x,q,ref,old_q,old_x,home):
    return history.history(x,q,ref,old_q,old_x,home)


def changes(a,b):
    n=min(len(a['commands']),len(b['commands']))
    return max(float(np.max(np.abs(np.asarray(a['commands'][j][4])-b['commands'][j][4]))) for j in range(n))


def fit():
    p=study.seal();paths=[ROOT/f'acquisition-{k}.json.gz' for k in (0,1)]
    if FIT.exists():
        n=_read(FIT)
        if n['protocol']!=_hash(study.PLAN) or any(_hash(Path(f))!=s for f,s in n['pins'].items()):
            raise ValueError('Changed exact physical acquisition or fit')
        return n
    docs=[_read(f) for f in paths];cards=[k for f in docs for k in f['batches']]
    expected={x['id']:{c['leg'] for c in x['cases']} for x in p['training']}
    current={x['id']:{c['case']['leg'] for c in x['cases']} for x in cards}
    if any(x['protocol_sha256']!=_hash(study.PLAN) for x in docs) or current!=expected:
        raise ValueError('Do not fit before every sealed physical receipt returns')
    qhome=np.array(_read(study.SOURCE)['ready']); counts=Counter();good=[];faults=[];status=[];positives=[];contrasts=[]
    for g in cards:
        for c in g['cases']:
            case=c['case'];branches=c['branches'];r0=g['id'];take=[]
            if len(branches)!=len(study.INTENTS):raise ValueError('Incomplete real alternatives')
            same=all(z['same_ball_with_tolerance'] for z in branches)
            exact=all(z['native_exact_arrival']==case['actual_arrival'] for z in branches)
            counts['complete_cases']+=1;counts['same_exact']+=exact;counts['same_with_resolution']+=same
            for z in branches:
                t0,x,q,ref,_=z['commands'][0]
                goal=descriptor(z['achieved_optical_departure'])
                success=z['actual_legal'] and z['actual_powered_reply']
                counts['all_physical_branches']+=1;counts['actual_paid']+=z['actual_legal'];counts['powered_answers']+=success
                counts['optical_two_planes']+=goal is not None
                same_public=np.array_equal(x,case['observed_key'])
                dose=bool(same and same_public and goal is not None)
                ck=cue(np.asarray(x),np.asarray(q),np.asarray(ref),qhome)
                if dose:
                    (good if success else faults).append((ck,goal,z['actual_legal']))
                if dose and success:
                    chars=z['commands'];stop=z['achieved_optical_departure']['clock'];n=0
                    for j,(t,now,before,reference,wire) in enumerate(chars[:-1]):
                        if t>stop or now is None or now[4]>=-.9:continue
                        q=np.array(before);ref=np.array(reference);x=np.array(now)
                        _,px,pq,*_=chars[max(0,j-1)]
                        key=primitive(x,q,ref,np.array(pq),np.array(px if px is not None else x),qhome)
                        # The next observed reference is exact actuation. No
                        # private desired action is substituted at limits.
                        label=np.array(chars[j+1][3][:5])
                        positives.append((np.r_[key,goal/GOAL_SCALE],label,r0));n+=1
                    counts['successful_conditional_branches']+=1;counts['label_rows']+=n
                take.append((z,goal,dose,success))
            pair_signatures=[]
            for (a,ga,oka,pa),(b,gb,okb,pb) in combinations(take,2):
                if not (oka and okb):continue
                comm=changes(a,b)
                if comm<=.045:continue
                dx=float(abs(ga[0]-gb[0]));dv=float(np.linalg.norm((ga-gb)/GOAL_SCALE))
                if dx<.065 or dv<.32:continue
                pair_signatures.append(dict(intent=[a['requested_planner_landing_x'],b['requested_planner_landing_x']],
                                            actual_x_far_plane=[ga[0],gb[0]],actual_goal_distance=dv,
                                            actual_max_signed_difference=comm,official_legal=[a['actual_legal'],b['actual_legal']],
                                            powered=[pa,pb]))
            if any(all(pair['powered']) for pair in pair_signatures):
                contrasts.append((r0,case['leg'],case['bucket']))
            status.append(dict(id=r0,leg=case['leg'],bucket=case['bucket'],physical_pairs=pair_signatures,strict_ball=exact,
                               branches=[dict(intent=b['requested_planner_landing_x'],paid=b['actual_legal'],answered=b['actual_powered_reply'],
                                              achieved=None if g is None else g.tolist(),stop=b['stop']) for b,g,*_ in take]))
    regions={b[0] for _,_,b in contrasts}
    proceed=(len({u for u,_,_ in contrasts})>=3 and {'l','r'}<=regions and len(positives)>=64)
    enough=dict(achieved_distinct_powered_pairs=contrasts,independent_release_count=len({u for u,_,_ in contrasts}),
                training_regions=sorted(regions),good_contexts=len(good),nonpowered_contexts=len(faults))
    if proceed:
        st,target,ids=map(np.asarray,zip(*positives,strict=True))
        winning_x=np.array([z[0] for z in good]);winning_g=np.array([z[1] for z in good])/GOAL_SCALE
        other_x=np.array([z[0] for z in faults]).reshape(-1,len(CONTEXT_SCALE))
        other_g=np.array([z[1] for z in faults]).reshape(-1,len(GOAL_SCALE))/GOAL_SCALE
        # Quantile is computed between separate recorded release histories;
        # repeating near-identical consecutive ticks cannot determine it.
        dist=[]
        for k in np.unique(ids):
            tree=cKDTree(st[ids!=k,:-len(GOAL_SCALE)]);d,_=tree.query(st[ids==k,:-len(GOAL_SCALE)])
            dist.extend(d)
        limit=float(np.clip(np.quantile(dist,.82)+.24,1.70,3.3))
        np.savez_compressed(MODEL,keys=st,target=target,ids=ids,winning_x=winning_x,winning_g=winning_g,
                            other_x=other_x,other_g=other_g,home=qhome,threshold=limit)
    names=[*paths,Path(__file__)]
    result=dict(protocol=_hash(study.PLAN),pins={str(a):_hash(a) for a in names},advance=bool(proceed),gate=enough,counts=dict(counts),
                model_sha256=_hash(MODEL) if proceed else None,all_results=status,
                criterion='At least three distinct physically achieved paired-power-positive releases with left and right support and real labels; '
                          'different achieved y−.65m lateral coordinate by at least 65 mm and materially different issued commands.')
    _write(FIT,result);print('TT416 learned actual goal evidence',counts,enough,'advance',proceed,flush=True)
    return result


def goal_choice(m,k):
    state=m['winning_x'];goals=m['winning_g'];d=np.linalg.norm(state-k,axis=1)
    j=np.flatnonzero(d<=2.8)
    if not len(j):return None
    order=j[np.argsort(d[j],kind='stable')[:12]];w=np.exp(-.5*(d/1.9)**2)
    u=np.linalg.norm(goals[order,None,:]-goals[None,:,:],axis=2)
    compatible=np.exp(-.5*(u/.87)**2)@w
    # Visible fault departures say whether this described goal reliably paid,
    # not what unplayed actions would do. Missing descriptions remain absent.
    a=m['other_x'];b=m['other_g']
    non=np.exp(-.5*(np.linalg.norm(a-k,axis=1)/1.8)**2)
    fail=(np.exp(-.5*(np.linalg.norm(goals[order,None,:]-b[None,:,:],axis=2)/.87)**2)@non)
    score=compatible/(compatible+fail+1.10)-.025*d[order]
    return goals[order[int(np.argmax(score))]].copy()


class Probe:
    """Select a demonstrated outgoing relation and issue one fresh direct command."""
    def __init__(self,m=None):
        self.base=study.direct_center.Carried(study.ORIGIN);self.m=m
        self.policy_hash=_hash(MODEL) if m is not None else _hash(study.ORIGIN)
        if m is not None:self.tree=cKDTree(m['keys'])
        self.begin()

    def begin(self):
        self.base.begin();self.calls=Counter();self.dist=[];self.selected=None;self.receiving=False
        self.prev_q=self.prev_x=None;self.lost=0;self.choices=[]
    def command(self,x,q,ref,stride,lo,hi):
        u,k,s=self.base.command(x,q,ref,stride,lo,hi);m=self.m
        if m is None:return u,k,s
        if x is not None:
            x=np.asarray(x);self.lost=0
            if x[4]>.9:
                self.selected=None;self.receiving=False
            elif x[4]<-.9 and -1.10<x[1]<study.PRE and not self.receiving:
                self.receiving=True;self.selected=goal_choice(m,cue(x,q,ref,m['home']))
                self.choices.append(None if self.selected is None else (self.selected*GOAL_SCALE).tolist())
                self.calls['chosen_goal']+=self.selected is not None
            if self.selected is not None:
                q0=q if self.prev_q is None else self.prev_q;x0=x if self.prev_x is None else self.prev_x
                key=np.r_[primitive(x,q,ref,q0,x0,m['home']),self.selected]
                d,i=self.tree.query(key,k=K)
                if d[0]<float(m['threshold']):
                    w=np.exp(-.5*(d/max(.38,d[6]))**2);_,j,num=np.unique(m['ids'][i],return_inverse=True,return_counts=True)
                    w/=np.sqrt(num[j]);w/=w.sum()
                    z=m['keys'][i]-key;y=m['target'][i];center=w@z;yy=w@y;delta=z-center
                    span=delta.T@(w[:,None]*delta)+.15*np.eye(len(key))
                    joint=yy-np.clip(center@np.linalg.solve(span,delta.T@(w[:,None]*(y-yy))),-.125,.125)
                    goal=ref.copy();goal[:5]=joint
                    direct=np.clip((np.clip(goal,lo,hi)-ref)/stride,-.8,.8)
                    gain=float(np.clip((float(m['threshold'])-d[0])/.58,0.,1.))
                    u=(1.-gain)*u+gain*direct;self.calls['goal_direct_motion']+=1
                    self.dist.append(float(d[0]));k=key
        else:
            self.lost+=1
            if self.lost>12:self.selected=None;self.receiving=False
        self.prev_q=q.copy();self.prev_x=None if x is None else x.copy()
        return u,k,s


@contextmanager
def held(p):
    d=p['decks']['wide'];root=ROOT/'wide-context';root.mkdir(exist_ok=True,parents=True)
    path=root/'active-plan.json'
    if not path.exists():_write(path,d)
    elif _read(path)!=d:raise ValueError('Changed preassigned unobserved full points')
    with patch.object(L,'seal',lambda:dict(full_active=d)),patch.object(L,'ROOT',root),patch.object(L,'N',study.N):
        yield


def play(role):
    p=study.seal();receipt=fit()
    if not receipt['advance']:raise ValueError('No adequate actually achieved basis; keep held closed')
    m=None
    if role=='learned':
        if _hash(MODEL)!=receipt['model_sha256']:raise ValueError('Changed physics-trained direct field')
        with np.load(MODEL) as z:m=dict(z)
    reader=Probe(m);path=ROOT/f'wide-{role}.json.gz';bench=study.direct_center.center.direct
    if path.exists() and any(r['tt386']['policy_sha256']!=reader.policy_hash for r in _read(path)['rows']):
        raise ValueError('Cannot append different actual reader')
    def act(*a,**kw):
        r=bench.play(reader)(*a,**kw)
        r['tt416']=dict(policy=role,public_goal_choice=(reader.choices if m is not None else []),learner_receipt=_hash(FIT))
        return r
    with (held(p),patch.object(MP,'play',act),patch.object(MP,'DeepField',lambda *a,**k:None),
          patch.object(G,'ContinuePlayer',bench.Checkpoint)):
        bench.benchmark.play(study.SOURCE,path,'mixed')
    done=L.h.finished(path,study.N)
    if any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in done['rows']):
        raise ValueError('No planner, future actions or contact/state observer at deployment')
    return done

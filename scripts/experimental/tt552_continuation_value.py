"""One supported Bellman policy-improvement step from real shutter play."""
import argparse
from pathlib import Path

import numpy as np

from . import tt540_innovation_actor as online, tt537_dense_streaks as shutter
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt552_continuation_value')
PLAN=ROOT/'protocol.json'
GATE=ROOT/'archive-gate.json'
MODEL=ROOT/'policy.json'
SEED=5521214
GAMMA=.72
RIDGE=.35
ACTIONS=np.array([[0.,0.],[1.,0.],[-1.,0.]])
DIM=11
GAIN=.12
SUPPORT_N=2
SUPPORT_R=1.50


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    stock=sorted(shutter.ROOT.glob('streak-*-shutter.json.gz'))
    practice=sorted(online.ROOT.glob('practice-*.json.gz'))
    archive_held=sorted(online.ROOT.glob('stock-*.json.gz'))
    assert len(stock)==24 and len(practice)==12 and len(archive_held)==8
    p=dict(schema='tt552-archive-supported-stock-value-policy-improvement',
        stock=[str(f) for f in stock],practice=[str(f) for f in practice],
        external_ordinary=[str(f) for f in archive_held],
        gamma=GAMMA,ridge=RIDGE,actions=ACTIONS.tolist(),
        reward='Official legal own return is one even if unanswered. Actual current arm fault zero. No label from '
               'no-feed before a playable receipt. Critic models continuation within a physical point; an actual '
               'next own receive bootstraps, an opponent terminal miss ends the point with the earned return. '
               'Unknown view of an existing next receipt is missing, not terminal. Whole-game exam retains legal win carry.',
        baseline='Fit ridge projected Bellman backups on 24 genuine TT537 shutter-stock points using a causal even stereo cue '
                 'on each actual arrival; no commanded option or future-clocks policy. Group weights equalize whole '
                 'original release. Compare Monte Carlo tail, constant value and error on six-fold whole-release splits plus '
                 'independent ordinary archived TT540 stock games. Transition target values clipped to nonnegative discounted horizon.',
        policy='Use only exact TT540 randomized zero or +/- transverse options with >=2 distinct nearby real firsthand '
               'practice releases of both the action and control. One supported improvement of the unchanged continuation, '
               'not extrapolating to repeatedly improved future actions. Use same signed head, same samples and same immediate '
               'return protection for both bootstrapped and factual next-hit controls. 8-clock ordinary live TT540 bounded '
               'feedback; pure camera/body trigger and stock next eligible receive. No held labels to choose features or fit.',
        controls='Factual r+gamma*observed next reward has equal current settings. Immediate head screens unsafe alternative. '
                 'Held planned independent whole-game experiment if capable, include stock, forecast version, factual version.',
        gate='Bootstrapped value must beat stock mean error on both held-release and independent ordinary observations, '
             'show nonnegative fractional predictive rank correlation, and result in differently supported choices '
             'relative to fitted observed-next at >=3 archived stock screen states on >=3 new parent streams. '
             'Otherwise no physics and no further shaping/tuning.',
        pins={str(f):_hash(f) for f in [Path(__file__),online.PLAN,shutter.PLAN,*stock,*practice,*archive_held]})
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Sealed real transition sources changed')
    return p


def clip(x):
    return np.clip(np.asarray(x),-3.,3.)


def main_feature(x):
    x=np.asarray(x)
    # Current lateral travel cue, not a planned collision or desired aim.
    side=(x[0]-max(0.,(-1.41-x[1])/min(-1.1,x[4]))*(-x[3]))/.24
    q=clip([side,x[0]/.22,(x[2]-.90)/.16,x[3]/.90,(x[4]+3.5)/1.1,x[5]/2.2,(x[1]+.57)/.16])
    return np.r_[1.,q,abs(q[0]),q[0]**2,q[4]**2]


def received(point,kind):
    facts=rally_outcomes(point['events'])
    at={}
    if kind=='windows':
        for w in point['windows']:
            j=w['leg']
            if j is not None and w['settlement']=='observed':
                if w['current']!=facts[j]:raise ValueError('Public outcome ledger does not match settled receipt')
                at[j]=w['pos']
    else:
        D=point['placements']['delivered']
        for j,o in enumerate(D):
            start=o['far_contact']['time']*60.
            end=D[j+1]['far_contact']['time']*60. if j+1<len(D) else len(point['actions'])
            if o['near_contact']:end=min(end,o['near_contact']['time']*60.)
            s=[a['optical'] for a in point['even'] if start<a['t']<end and a['optical'] is not None
               and -.98<a['optical'][1]<-.49 and a['optical'][4]<-1.1]
            if s:at[j]=s[0]
    return facts,at


def stock(paths,kind):
    rows=[]
    for p in paths:
        u=_read(Path(p));origin=u['points'][0]['card']['id']
        for point in u['points']:
            R,X=received(point,kind)
            for j,s in sorted(X.items()):
                r=R[j]
                if r['reward'] is None or j+1<len(R) and j+1 not in X:continue
                tail=sum(GAMMA**(k-j)*v['reward'] for k,v in enumerate(R) if k>=j and v['reward'] is not None)
                rows.append(dict(group=origin,ball=point['card']['id'],leg=j,state=s,successor=X.get(j+1),
                                 reward=r['reward'],discounted_factual=tail,width=point['card']['exposure']))
    return rows


def randomized(paths):
    rows=[]
    for p in paths:
        u=_read(Path(p));origin=u['points'][0]['card']['id']
        for point in u['points']:
            R,X=received(point,'windows')
            for a in point['windows']:
                j=a['leg']
                qualify=[bool(np.array_equal(k,a['a'])) for k in ACTIONS]
                if not a['sampled'] or a['settlement']!='observed' or not any(qualify):continue
                if R[j]['reward'] is None or j+1<len(R) and j+1 not in X:continue
                if j+1<len(R):
                    w=[r for r in point['windows'] if r['leg']==j+1 and r['settlement']=='observed']
                    if len(w)!=1 or any(w[0]['a']):raise ValueError('Actual successor receipt was not restored stock')
                rows.append(dict(group=origin,ball=point['card']['id'],leg=j,state=X[j],
                    successor=X.get(j+1),reward=R[j]['reward'],
                    unweighted_next=R[j+1]['reward'] if j+1<len(R) else 0.,
                    action=qualify.index(True),visual=a['visual']))
    return rows


def weight(rows):
    g=np.array([r['group'] for r in rows])
    return np.array([len(g)/(len(set(g))*np.sum(g==i)) for i in g])


def ridge(x,y,weights,regular):
    return np.linalg.solve(x.T@(weights[:,None]*x)+regular,x.T@(weights*y))


def feval(R,iters=18):
    X=np.asarray([main_feature(q['state']) for q in R])
    took=np.asarray([q['successor'] is not None for q in R])
    T=np.asarray([main_feature(q['successor']) if q['successor'] is not None else np.zeros(DIM) for q in R])
    Y=np.array([q['reward'] for q in R])
    W=weight(R);regular=np.eye(DIM)*RIDGE;regular[0,0]=1.e-4
    beta=np.zeros(DIM)
    for _ in range(iters):
        step=Y+GAMMA*took*np.clip(T@beta,0.,1./(1.-GAMMA))
        beta=ridge(X,step,W,regular)
    MC=ridge(X,np.array([r['discounted_factual'] for r in R]),W,regular)
    avg=float(np.average([r['discounted_factual'] for r in R],weights=W))
    return beta,MC,avg


def predict(v,S):
    if S is None:return 0.
    return float(np.clip(main_feature(S)@v,0.,1./(1.-GAMMA)))


def metrics(rows,scores):
    y=np.array([z['discounted_factual'] for z in rows]);w=weight(rows)
    out={}
    for k,x in scores.items():
        x=np.asarray(x)
        out[k]=dict(rms=float(np.sqrt(np.average((x-y)**2,weights=w))),corr=float(np.corrcoef(x,y)[0,1])
                    if np.std(x)>1.e-9 else None)
    return out


def validate(N,E):
    groups=sorted(set(r['group'] for r in N));all_=[];scores={k:[] for k in ('TD','MC','mean')}
    for i in range(6):
        H=set(groups[i::6])
        remaining=[r for r in N if r['group'] not in H];te=[r for r in N if r['group'] in H]
        v,m,z=feval(remaining);all_.extend(te)
        for r in te:
            scores['TD'].append(predict(v,r['state']));scores['MC'].append(predict(m,r['state']));scores['mean'].append(z)
    v,m,z=feval(N)
    external=metrics(E,dict(TD=[predict(v,w['state']) for w in E],MC=[predict(m,w['state']) for w in E],mean=[z]*len(E)))
    return metrics(all_,scores),external,v


def action_features(s,a):
    g=main_feature(s)
    subset=g[[0,8,5,3]]
    extra=np.r_[subset*(a==1),subset*(a==2)]
    return np.r_[g,extra]


def learn(N,A,v):
    X=np.array([action_features(q['state'],q['action']) for q in A])
    W=weight(A);R=np.diag([.35]*DIM+[3.5]*8);R[0,0]=1.e-4
    Y=[r['reward'] for r in A]
    TD=np.array([r['reward']+GAMMA*predict(v,r['successor']) for r in A])
    MC=np.array([r['reward']+GAMMA*r['unweighted_next'] for r in A])
    return dict(immediate=ridge(X,Y,W,R).tolist(),TD=ridge(X,TD,W,R).tolist(),MC=ridge(X,MC,W,R).tolist(),support=A)


def act(model,mode,s,exclude=None):
    if mode=='stock':return 0
    Z=[q for q in model['support'] if q['group']!=exclude]
    # Supported exact behavior options only. Distances in deliberately
    # small normalized optical space, not future actions or outcomes.
    y=main_feature(s)[[1,3,4,5,6]]
    scores0=np.array([np.linalg.norm((main_feature(r['state'])[[1,3,4,5,6]]-y)*[1.,.5,.375,.60,.45])
                      for r in Z])
    available=[a for a in range(3) if len({r['group'] for r,d in zip(Z,scores0) if d<=SUPPORT_R and r['action']==a})>=SUPPORT_N]
    if 0 not in available:return 0
    vals=np.array([action_features(s,a) for a in range(3)])
    imm=vals@model['immediate'];scores=vals@model[mode]
    feasible=[a for a in available if a==0 or (imm[a]>=imm[0]-.025 and scores[a]>=scores[0]+GAIN)]
    return max(feasible,key=lambda a:scores[a])


def main():
    p=seal()
    N=stock(p['stock'],'even');E=stock(p['external_ordinary'],'windows');A=randomized(p['practice'])
    ids=[set(r['group'] for r in X) for X in (N,E,A)]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i)):
        raise ValueError('Stock, randomized practice and external state screen not source-disjoint')
    cross,external,v=validate(N,E)
    m=learn(N,A,v)
    moves=[dict(id=r['group'],leg=r['leg'],td=act(m,'TD',r['state']),mc=act(m,'MC',r['state'])) for r in E]
    changed=[q for q in moves if q['td']!=q['mc']]
    go=(cross['TD']['rms']<cross['mean']['rms'] and external['TD']['rms']<external['mean']['rms']
        and min(cross['TD']['corr'],external['TD']['corr'])>=0.
        and len(changed)>=3 and len({r['id'] for r in changed})>=3)
    j=dict(stock_n=len(N),randomized_n=len(A),randomized_action_counts=[sum(z['action']==i for z in A) for i in range(3)],
           external_n=len(E),cross_release=cross,external=external,screen=moves,disagreements=len(changed),
           distinct_disagreement_groups=len({r['id'] for r in changed}),go_to_native=bool(go))
    _write(GATE,j)
    if go:_write(MODEL,dict(protocol=_hash(PLAN),value=v.tolist(),**m))
    print({k:w for k,w in j.items() if k!='screen'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','archive'))
    a=p.parse_args()
    if a.stage=='seal':print(_hash(PLAN) if PLAN.exists() else seal()['schema'])
    else:main()

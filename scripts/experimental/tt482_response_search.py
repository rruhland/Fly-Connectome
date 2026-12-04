"""Paired whole-point trust-region search in measured, incumbent-protected response space."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from . import tt482_response_course as c
from .tt435_effect_report import pair
from .tt475_effect_report import summarize_scores
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


RULE=c.ROOT/'search-protocol.json';MODEL=c.ROOT/'checkpoint.json';HELD=c.ROOT/'fresh-physical.json.gz';REPORT=c.ROOT/'results.json'
STEPS=(.85,.68,.55);DIM=3


def seal():
    q=c.seal();pins={str(f):_hash(f) for f in (Path(__file__),c.PLAN,c.response.PLANT)}
    if RULE.exists():
        p=_read(RULE)
        if p['pins']!=pins:raise ValueError('Changed preassigned train reward or operator')
        return p
    p=dict(pins=pins,method='Compare signed coordinate trials in the top three attained failure-versus-protected action geometries. '
           'Each of three successive generations receives four previously unused optimization starts and one separate later-draw '
           'alternative on a physically identical base opening, with opponent seeds matched across all candidates. '
           'Keep the current champion on ambiguity and retain the fixed unmodified checkpoint.',
           objective='First 6 actual legal own scores weighted 1 each, 7–10 weighted .20 each, plus .12 for crossing zero. '
                     'An unanswered winner earns full score. No extra penalty for the far side missing and no non-scoring surrogate.',
           promotion='At most one actual signed candidate per generation enters separate fixed eight full native validation points. '
                     'Require validation gain in mean reward, at least an extra real legal return, nondecreasing legal median, and '
                     'no more zero-games than the currently carried frozen incumbent. Freeze before independent full-game exam.',
           steps=list(STEPS),dim=DIM,developed_rollout_length='Full native points to point award for fitness and validation. '
                'Fresh play carries over each legitimate point winner into the next assigned physical serve, no reset across an arm fault. '
                'One finite reserve, and any exhausted carried stream is reported unresolved rather than completed.')
    _write(RULE,p);return p


def gram(rows):
    """Attainable signed motor sensitivity aggregated once per actual receipt."""
    good=[];bad=[];g_states=[];b_states=[];source=Counter()
    for row in rows:
        if not row['key'].startswith('practice/'):continue
        r=row['game'];public=r['public'];f,_,_=c.base.scopes_labels(r['events']);out=rally_outcomes(r['events'])
        if len(f)!=len(out):raise ValueError('Confused actual camera windows and referee labels')
        for j,(t,v) in enumerate(zip(f,out,strict=True)):
            end=f[j+1] if j+1<len(f) else float('inf');start=max(1,int(t));bs=[]
            until=next((q['time']*60 for q in r['events'] if q['kind']=='legal_return' and q['side']==1 and t<=q['time']*60<end),end)
            if not np.isfinite(until):until=len(public)
            for k in range(start,min(len(public),int(np.ceil(until)))):
                tick,x,q,ref,u=public[k];s=c.transform(x,q,public[k-1][2]);
                if s is None:continue
                # Clip-prone in both-sign experiments contributes less preflight authority.
                avail=np.sqrt(np.clip((.80-np.abs(np.asarray(u[:5])))/.30,.12,1.));bs.append((avail[:,None]*s)[None])
            if not bs:continue
            x=np.concatenate(bs);G=np.einsum('rja,rjb->ab',x,x)/len(x);source['paid' if v['legal'] else 'fault']+=1
            (good if v['legal'] else bad).append(G);(g_states if v['legal'] else b_states).append(x)
    if len(good)<8 or len(bad)<6:raise ValueError('Insufficient actual paid/fault contrast windows')
    return np.mean(good,axis=0),np.mean(bad,axis=0),g_states,b_states,source


def subspace():
    seal();src=_read(c.BASE)
    if len(src['rows'])!=c.N['practice']+c.N['valid']+len(c.seal()['extra_lotteries']):raise ValueError('Incomplete physical control course')
    if c.SUB.exists():
        d=_read(c.SUB)
        if d['controls']!=_hash(c.BASE) or d['rules']!=_hash(RULE):raise ValueError('Changed measured motor basis')
        return d
    P,F,good,bad,groups=gram(src['rows']);reg=max(.003,.10*np.trace(P)/c.D)
    eigen,V=eigh(F,P+reg*np.eye(c.D),subset_by_index=[c.D-DIM,c.D-1]); raw=V[:,::-1]
    for k in range(DIM):
        v=raw[:,k];raw[:,k]*=np.sign(v[np.argmax(np.abs(v))])
        # Keep each direction within a validated perturbation scale. Its metrics
        # below report actual public support and not a guaranteed legal stroke.
        a=np.concatenate([q@raw[:,k] for q in bad]);m=np.quantile(abs(a),.85)
        raw[:,k]*=.23/max(m,.16)
    def distribution(q):
        z=np.concatenate([r@raw for r in q]);mx=np.concatenate([np.max(np.abs(r@raw),axis=(0,1))[None] for r in q]);
        return dict(rms=np.sqrt(np.mean(z*z,axis=(0,1))).tolist(),receipt_max_median=np.median(mx,axis=0).tolist(),
                    material_opportunities=(mx>.12).sum(0).tolist())
    a,b=distribution(good),distribution(bad)
    # Motion is computed in attainable calibrated body response coordinates.
    # Signed command change and resulting pay are observed separately in real games.
    advance=bool(np.all(np.asarray(b['material_opportunities'])>=4) and np.min(eigen)>1.25)
    row=dict(controls=_hash(c.BASE),rules=_hash(RULE),matrix=raw.tolist(),ratio=eigen[::-1].tolist(),paid=a,fault=b,
             informative=advance,protected_windows=groups['paid'],fault_windows=groups['fault'])
    _write(c.SUB,row);print('TT482 constrained true response support',row['ratio'],a,b,advance,flush=True);return row


def utility(q):
    n=q['own'];return min(n,6)+.20*min(4,max(n-6,0))+.12*bool(n)


def summary(a):
    s=np.array([x['game']['own'] for x in a]);return dict(scores=s.tolist(),median=float(np.median(s)),zero=int(sum(s==0)),
               legal=int(sum(s)),utility=float(sum(utility(x['game']) for x in a)),five=int(sum(s>=5)),active=sum(bool(x['game']['impulse']) for x in a))


def verify_candidate(base,other):
    b=base['game'];a=other['game'];X=b['placements']['delivered'];Y=a['placements']['delivered'];
    if bool(X)!=bool(Y):raise ValueError('Changed physical legality of opening feed under the same lottery')
    if X and c.base.raw_policy.prior.arrival(b['events'],X[0])!=c.base.raw_policy.prior.arrival(a['events'],Y[0]):
        raise ValueError('Both exploration signs require identical real opening input')


def run(cores):
    seal();z=subspace();P=c.seal();jobs={r['key']:r for r in _read(c.BASE)['rows']};
    if not z['informative']:
        _write(REPORT,dict(advance=False,reason='no low-interference attained response authority',subspace=_hash(c.SUB)));return None
    U=np.asarray(z['matrix']);rng=np.random.default_rng(c.SEED+18);current=np.zeros(DIM);early0=P['rounds']['practice']['assessment'];valid=P['rounds']['valid'];
    oldv=[jobs[f"valid/{g['id']}"] for g in valid['assessment']];log=[];M=np.eye(DIM)
    for i,step in enumerate(STEPS):
        decks=P['rounds']['practice'];g=early0[4*i:4*i+4]+[P['extra_lotteries'][i]];
        doc=c.ROOT/f'generation-{i+1}.json';positions=[current.copy()]
        for ax in rng.permutation(DIM):
            for s in (-1,1):positions.append(np.clip(current+s*step*M[ax],-1.35,1.35))
        vectors=[(U@p).tolist() for p in positions];signature=digest_json_lite((positions,g,z['controls']));
        jr=[]
        for j,vector in enumerate(vectors):
            if j==0 and not np.any(current):continue
            for k,x in enumerate(g):jr.append((f'{j}/{k}',x,decks['shots'][str(x['id'])],vector))
        S=c.batch(c.ROOT/f'generation-{i+1}-native.json.gz',jr,cores,signature);B={r['key']:r for r in S['rows']};
        control=[jobs[f"{'reissued' if 'future_seed' in j else 'practice'}/{j['id']}"] for j in g]
        sets=[control if j==0 and not np.any(current) else [B[f'{j}/{k}'] for k in range(len(g))] for j in range(len(vectors))];
        for many in sets:
            for a,b in zip(control,many,strict=True):verify_candidate(a,b)
        rank=[summary(a) for a in sets];key=lambda j:(rank[j]['utility'],rank[j]['median'],-rank[j]['zero'],rank[j]['legal'],-j)
        idx=max(range(len(positions)),key=key);y=positions[idx];promote=False; r0=summary(oldv);r1=None
        if idx:
            items=[(f"valid/{x['id']}",x,valid['shots'][str(x['id'])],vectors[idx]) for x in valid['assessment']]
            T=c.batch(c.ROOT/f'generation-{i+1}-validation.json.gz',items,cores,digest_json_lite(y));NS=T['rows'];r1=summary(NS)
            for a,b in zip(oldv,NS,strict=True):verify_candidate(a,b)
            promote=bool(r1['utility']>r0['utility'] and r1['legal']>r0['legal'] and r1['median']>=r0['median'] and r1['zero']<=r0['zero'])
            if promote:current=y.copy();oldv=NS
        d=dict(generation=i+1,settings=positions,training=rank,nominal_plan=[dict(id=x['id'],future=x.get('future_seed')) for x in g],
               candidate=idx,validation=[r0,r1],promoted=promote,current=current.copy());
        d['settings']=[p.tolist() for p in d['settings']];d['current']=d['current'].tolist();_write(doc,d);log.append(d)
        print('TT482 paired whole-point update',i+1,idx,rank[0],rank[idx],r0,r1,'carry',promote,flush=True)
    save=dict(protocol=_hash(c.PLAN),search=_hash(RULE),subspace=_hash(c.SUB),rounds=log,advance=bool(np.any(current)),
              policy=(U@current).tolist(),coordinates=current.tolist(),validation=summary(oldv))
    _write(MODEL,save)
    if not save['advance']:_write(REPORT,dict(advance=False,reason='no frozen development promotion',model=_hash(MODEL),rounds=log))
    return save


def digest_json_lite(s):
    from .tt19_view_full_game import digest_json
    def packed(q):
        if isinstance(q,np.ndarray):return q.tolist()
        if isinstance(q,(list,tuple)):return [packed(x) for x in q]
        return q
    return digest_json(packed(s))


def actual_held(cores):
    from .tt482_response_transfer import held
    return held(cores)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','preflight','train','held'));p.add_argument('--cores',nargs='+',type=int,default=[4]);a=p.parse_args()
    if a.stage=='seal':seal()
    elif a.stage=='preflight':subspace()
    elif a.stage=='train':run(a.cores)
    else:actual_held(a.cores)

"""Preallocate TT503 stock sources, actual nearby return families, and a later exam."""
from pathlib import Path
import numpy as np
from . import tt507_paid_phase_course as servo,tt512_protected_capture as archive
from . import tt510_court_runtime as speed
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt516_recurring_error')
PLAN=ROOT/'protocol.json'
SEED=5162407
RESIDUE=1
NEAR=servo.STOCK
M=servo.M
DRAW=M.draw

def grade(receipt,outcome,terminal):
    if outcome['legal']:return 'legal'
    if outcome['reward'] is None:return 'unresolved'
    if receipt['near_contact'] and terminal in ('own_half','net'):return 'short'
    if receipt['near_contact'] and terminal=='long_past_endline':return 'long'
    return 'other'

def views(p):
    t=(p.get('terminal') or {}).get('reason')
    return [dict(leg=i,kind=grade(r,o,t),paid=o['legal'],powered=o['powered'],terminal=t,touch=bool(r['near_contact']),
                 lane=r['observed_lane'],nominal=r['target'])
            for i,(o,r) in enumerate(zip(rally_outcomes(p['events']),p['placements']['delivered'],strict=True))]

def order(z):return digest_json([SEED,z['id'],z.get('leg',0)])

def origins():
    A=servo.phase.ROOT;B=servo.ROOT/'transfer';F=sorted([*A.glob('streak-??-phased.json.gz'),*B.glob('new-??-original.json.gz')])
    H=[];opp=[];families=[];used=set()
    if len(F)!=40:raise ValueError('Need the 40 stock sources used in the TT514 retrospective census')
    for f in F:
        p=_read(f)['points'][0];i=p['card']['id']
        H.append(dict(id=i,file=str(f),card=p['card'],shot=p['shot']))
        opp.extend(dict(id=i,scope=p['card']['exposure'],**q) for q in views(p))
    paid={(r['id'],r['leg']) for r in opp if r['paid']}
    for ki,w,n in [('short','compact',2),('short','lateral',1),('long','lateral',1)]:
        P=sorted((o for o in opp if o['kind']==ki and o['scope']==w and 1<=o['leg']<=8 and o['nominal'] is not None
                  and (o['id'],o['leg']-1) in paid),key=order)
        new=[o for o in P if o['id'] not in used][:n]
        if len(new)!=n:raise ValueError('Insufficient actual reached physical family parents')
        for a in new:used.add(a['id']);families.append(a)
    N=[]
    for ki,total in [('short',10),('long',4),('legal',8)]:
        Q=[];decks=[sorted((o for o in opp if o['kind']==ki and o['scope']==w),key=order) for w in ('compact','lateral')]
        for j in range(max(map(len,decks))):
            for side in decks:
                if j>=len(side):continue
                o=side[j]
                if o['id'] in used:continue
                used.add(o['id']);Q.append(o)
                if len(Q)==total:break
            if len(Q)==total:break
        if len(Q)!=total:raise ValueError('Insufficient actual independent prior state/application strata')
        N.extend(dict(o,role='independent_hold' if j in (0,3) else 'practice') for j,o in enumerate(Q))
    return H,N,families

def allocate():
    pool,raw=servo.match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool();g=NEAR.source.G
    manifests=set(g.manifests(before=516))
    for d in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if d==ROOT:continue
        for pat in ('**/protocol.json','*plan.json','*allocation.json','**/streak-*.json.gz','**/new-*-original.json.gz'):
            manifests.update(d.glob(pat))
    for f in sorted(manifests):
        v=_read(f)
        for a in g.fresh.records(v):
            i=a.get('id',a.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(a[k] for k in ('seed','reply_seed') if isinstance(a.get(k),int))
        c=v.get('continuation_ids',[]) if isinstance(v,dict) else []
        if len(c)<=256:deny.update(q for q in c if isinstance(q,int))
    fp=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    H={fp(i) for i in deny if i in raw};J=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16!=RESIDUE or fp(i) in H:continue
        H.add(fp(i));J.append(i)
    rng=np.random.default_rng(SEED);rng.shuffle(J)
    if len(J)<54:raise ValueError('Insufficient novel measured starts')
    def fresh():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    def make(i,j):return dict(pool.card(i,'full',j,fresh()),index=j,opening='random',profile='reach',reply_seed=fresh(),
                              exposure=('compact','lateral')[j%2])
    c=[make(i,j) for j,i in enumerate(J[:22])]
    return dict(stock=c[:6],assessment=c[6:],continuation_ids=J[22:54],shots={str(z['id']):pool.rotate(raw[z['id']]) for z in c})

def family_requests(f):
    rng=np.random.default_rng([SEED,f['id'],f['leg']]);d=np.asarray(f['nominal']);s=np.array([.070,.016,.015,.16])
    X=rng.uniform(-1.,1.,(5,4))*s;X[:,0]=rng.permutation(np.linspace(-.07,.07,5))
    bound=.26 if f['scope']=='compact' else .50
    return np.clip(d+X,[-bound,-1.329,1.036,3.30],[bound,-1.244,1.108,3.90]).tolist()

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in p['pins'].items()):raise ValueError('Changed physical archive or course')
        return p
    ROOT.mkdir(parents=True,exist_ok=True);H,N,F=origins();A=allocate()
    for k,o in enumerate(F):o['role']='family_hold' if k==3 else 'practice';o['requests']=family_requests(o)
    for j,c in enumerate(A['stock']):N.append(dict(id=c['id'],role='independent_hold' if j%3==2 else 'practice',leg=j%2,kind='unselected-new'))
    p=dict(schema='tt516-stock-recurrent-short-long-lateral-practice',seed=SEED,archives=H,natural=N,families=F,**A,
       pins={str(f):_hash(f) for f in (Path(__file__),archive.DATA,Path(archive.__file__),
              servo.phase.PLAN,servo.phase.WEIGHTS,NEAR.PLAN,NEAR.ROOT/'residual.npz',
              speed.ROOT/'comparison.json',Path(speed.__file__),Path(NEAR.local.partner.__file__),*[Path(x['file']) for x in H])},
       risk='All actual stock first-point balls from 40 archive starts and six new ordinary games. Pre-action camera/body cue, '
            'no native motion as learner input. No feed and missing cues count against coverage, not as a near miss.',
       practice='22 actual archived parent releases in touched short/long/paid strata and six freshly drawn stock parents. Four other '
                'parents provide five truly actuated next requests after a legally paid original stroke. No replacement for failed feed. '
                'Families group by parent. Sixteen new original complete-streak starts do not enter training or validation.')
    _write(PLAN,p);return p

if __name__=='__main__':print([(q['id'],q['leg'],q['role']) for q in seal()['natural']],flush=True)

"""Compare one feedback readout with a paid-reception-level mixture on actual points."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import softmax

from . import tt423_state_history as history, tt425_carried_history as carried, tt426_achieved_history as held
from . import tt411_course_report as report_base
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt428_movement_families')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'families.npz'
FIT=ROOT/'fit.json'
RAILS=Path('artifacts/tt398_noisy_teacher/disturbed-teacher.json.gz')
MIXED=tuple(Path('artifacts')/p for p in ('tt406_wide_handoff/practice-teach.json.gz','tt410_early_whole_motion/early-teach.json.gz'))
A=history.assay
C,G,MP,D,L=held.C,held.G,held.MP,held.D,held.L
BASE=A.wider.MODEL
N=16
MODES=3
N_ITER=15
RIDGE=3.
SHRINK=2.
TEMP=.048
AUTHORITY=.55
SEED=4281203
DT=history.DT
GATE_FEATURES=np.r_[np.arange(23),np.arange(24,23+history.WIDTH,4)]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(q))!=v for q,v in p['pins'].items()):raise ValueError('Frozen sources, parameters or physical deck changed')
        return p
    pool=L.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS);_,_,used,deny,bounds,_=pool.reference.candidate_pool()
    sources=tuple(history.sources())+tuple(carried.ROOT/f'{k}.json.gz' for k in carried.BLOCKS)+MIXED
    for f in G.manifests(before=428):
        for v in G.fresh.records(_read(f)):
            idx=v.get('id',v.get('release'))
            if isinstance(idx,int):deny.add(idx)
            used.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    for f in sources:
        for c in _read(f)['cards']:
            deny.add(c['id']);used.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    finger=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    prev={finger(i) for i in deny if i in raw};available=[]
    for i in sorted(pool.eligible(raw,deny,bounds),key=lambda j:pool.rotate(raw[j])['pos_x']):
        if i%16==8 and finger(i) not in prev:available.append(i);prev.add(finger(i))
    rng=np.random.default_rng(SEED);sets={k:[] for k in ('mixed','wider')}
    for q in np.array_split(available,4):
        d=list(map(int,rng.choice(q,N//2,replace=False)));sets['mixed'].extend(d[:N//4]);sets['wider'].extend(d[N//4:])
    def rs():
        while (k:=int(rng.integers(1,2**30))) in used:continue
        used.add(k);return k
    ROOT.mkdir(exist_ok=True,parents=True);decks={}
    for law,q in sets.items():
        rng.shuffle(q)
        cards=[dict(pool.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(q)]
        decks[law]=dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in q},cap=G.CAP)
        _write(ROOT/f'{law}-plan.json',decks[law])
    _write(ROOT/'active-plan.json',decks['mixed'])
    files=(*sources,RAILS,Path(__file__),Path(history.__file__),history.PLAN,BASE,G.FEEDS,G.COURSE.OPTIC,L.SOURCE,G.weights(L.SOURCE),
           A.lesson.SOURCE,G.weights(A.lesson.SOURCE),ROOT/'active-plan.json',ROOT/'mixed-plan.json',ROOT/'wider-plan.json')
    p=dict(schema='tt428-paid-reception-mixture-of-recurrent-feedback',seed=SEED,residue=8,n=N,modes=MODES,em_steps=N_ITER,ridge=RIDGE,
       body_feedback_authority=AUTHORITY,pins={str(f):_hash(f) for f in files},sources=[str(f) for f in sources],decks=decks,
       training='Use the exact same physically earned pre-contact signed action residual rows and weights for both policies. '
                'Fit one ordinary ridge model or three ridge readouts with one latent family per complete paid-and-powered reception. '
                'EM responsibility follows whole-reception action fit. Its weak causal prior and final scalar scores are fitted '
                'from the same early stable camera + body feature at which deployment commits its mode. No stroke types or outcome goals.',
       running='Both play one current joint delta with identical limits, current history, phase, .55 action authority and base TT412 '
               'recovery. Before an eligible early cue they share the single readout. Mixture chooses one mode at its first two '
               'coherent inward packets and keeps it through that arrival. Never retrieve any stroke tape or call a near planner.',
       exam='One fixed fresh 16-point harder mixed TT381 panel and one separate new 16-point stock wider TT256 panel. '
            'Same original measured launches, independent far seeds, all natural points and genuine refusals. '
            'Use the unchanged data-matched single-head as reference. No refit or mode choice after assessment. '
            'A positive result needs fresh same-input improvements, longer typical points, and wider retention.')
    _write(PLAN,p);print('TT428 sealed',sets,'eligible',len(available),flush=True);return p


class Cue:
    """A causal first inward agreement; learned family may stay set through optical drops."""
    def __init__(self):self.previous=None;self.locked=False;self.missing=0
    def observe(self,x,phase):
        if x is None:
            self.missing+=1;return False
        if x[4]>.9 or (self.missing>26 and x[1]>-.40):self.locked=False;self.previous=None
        self.missing=0
        q=self.previous;self.previous=x
        if self.locked or q is None or phase!=-1:return False
        if (-1.17<x[1]<-.51 and x[4]<-1.10 and q[4]<-1. and x[1]<=q[1]+.016 and q[1]<-.43):
            self.locked=True;return True
        return False


def read_grouped(p):
    rails=_read(RAILS)['rows'][0]['tt398'];stride,lo,hi=(np.array(rails[k]) for k in ('stride','lower','upper'))
    cases=[];train=set();summary=[]
    for f in map(Path,p['sources']):
        d=_read(f);mem=history.Memory(d['ready']);before=len(cases)
        for r in d['rows']:
            release=r['shot']['id'];u=np.asarray(r['actions']);ptr=r.get('tt408') or r.get('tt406')
            if release in train:raise ValueError('Repeated source launch')
            train.add(release);mem.reset();cue=Cue();phase_field=C.PhaseField() if f in MIXED else None
            opts={v['leg']:v for v in r['placements']['delivered']};view=[]
            for j,b in enumerate(ptr['sensor']):
                x=b.get('camera',b.get('x'));x=None if x is None else np.asarray(x);q,ref=(np.array(b[k]) for k in ('q','ref'))
                enc=mem.observe(x,q,ref);sig=b['phase'];v=b.get('plain')
                if phase_field is not None:
                    raw,_,ps=phase_field.command(x,q,ref,stride,lo,hi);v=raw
                    if ps!=sig:raise ValueError('Unmatched phase while reconstructing standard signed command')
                if j!=b['tick'] or len(u)!=len(ptr['sensor']):raise ValueError('Public and issued clocks differ')
                opt=cue.observe(x,sig)
                view.append((x,sig,enc,u[j,:5]-np.asarray(v)[:5],1. if b['owner'] is not None else .45,opt))
            for leg,o in opts.items():
                if not (o['near_landed'] and leg+1 in opts and o['near_contact']):continue
                lo0=max(0,int(o['far_contact']['time']/DT));hi0=min(len(view)-1,int(o['near_contact']['time']/DT))
                sel=[a for a in view[lo0:hi0+1] if a[0] is not None and a[1]==-1]
                starts=[i for i,v in enumerate(sel) if v[-1]]
                if len(sel)<4 or not starts or len(sel)-starts[0]<3:continue
                c=starts[0];x=np.stack([v[2] for v in sel]);y=np.stack([v[3] for v in sel]);w=np.array([v[4] for v in sel]) / np.sqrt(len(sel)/20.)
                cases.append(dict(r=release,leg=leg,X=x,Y=y,w=w,cue=x[c,GATE_FEATURES],clock=c))
        summary.append(dict(path=str(f),games=len(d['rows']),receptions=len(cases)-before))
    if train&{q['id'] for d in p['decks'].values() for q in d['assessment']}:raise ValueError('Practice leaked into assessment')
    if len(cases)<200:raise ValueError('Not enough earned physical movement family evidence')
    return cases,train,summary,(stride,lo,hi)


def pack(cases):
    lengths=np.array([len(c['X']) for c in cases]);groups=np.repeat(np.arange(len(cases)),lengths);starts=np.r_[0,np.cumsum(lengths)[:-1]]
    return (np.concatenate([c[k] for c in cases]) for k in ('X','Y','w')),groups,starts,np.stack([c['cue'] for c in cases])


def train(cases):
    raw,g,b,cue=pack(cases);X,Y,w=raw;eye=np.eye(X.shape[1]);base=np.linalg.solve(X.T@(w[:,None]*X)+RIDGE*eye,X.T@(w[:,None]*Y))
    err=Y-X@base;parts=[]
    for z,j in zip(cases,b,strict=True):
        d=err[j:j+len(z['X'])];parts.append(np.concatenate([a.mean(axis=0) for a in np.array_split(d,4)]))
    _,classes=kmeans2(np.asarray(parts),MODES,iter=22,minit='++',seed=SEED,missing='raise')
    r=.025+.925*np.eye(MODES)[classes];heads=np.zeros((MODES,len(eye),5));training_curve=[]
    gc=cue.T@cue+5.*np.eye(cue.shape[1]);wm=np.add.reduceat(w,b)
    for j in range(N_ITER):
        for k in range(MODES):
            w0=w*r[g,k];heads[k]=np.linalg.solve(X.T@(w0[:,None]*X)+(RIDGE+SHRINK)*eye,X.T@(w0[:,None]*Y)+SHRINK*base)
        y=np.einsum('ij,kjn->ikn',X,heads,optimize=True);loss=np.mean((Y[:,None,:]-y)**2,axis=2)
        loss=np.add.reduceat(w[:,None]*loss,b,axis=0)/wm[:,None]
        score=np.log(.02+.94*r);score-=score.mean(axis=1,keepdims=True)
        router=np.linalg.solve(gc,cue.T@score)
        # A soft early prior learns which of the whole-reception fits is reachable from causal evidence.
        # All clocks of a physical reception share one responsibility; the arm never sees this action fit online.
        r=.006+(.982)*softmax(.52*(cue@router)-loss/TEMP,axis=1)
        training_curve.append(dict(step=j,posterior=np.mean(r,0).tolist(),weighted_cost=float(np.mean(sum((r*loss).T)))))
    score=np.log(.018+.946*r);score-=score.mean(axis=1,keepdims=True);router=np.linalg.solve(gc,cue.T@score)
    return base,heads,router,r.argmax(axis=1),training_curve


def fit():
    p=seal()
    if FIT.exists():
        f=_read(FIT)
        if f['protocol']!=_hash(PLAN) or f['model']!=_hash(MODEL):raise ValueError('Frozen acquisition changed')
        return f
    cases,train_ids,sources,rails=read_grouped(p)
    ids=sorted({c['r'] for c in cases});np.random.default_rng(SEED+8).shuffle(ids);test=set(ids[:len(ids)//5]);a,b=([],[])
    for c in cases:(b if c['r'] in test else a).append(c)
    old,heads,route,_,_=train(a);scores=[]
    for c in b:
        x,y,w,cut=(c[k] for k in ('X','Y','w','clock'));x=x[cut:];y=y[cut:];w=w[cut:]
        dev=((x@old-y)**2).mean(axis=1);cands=np.mean((np.einsum('ij,kjn->ikn',x,heads)-y[:,None,:])**2,axis=2)
        ms=w@cands/w.sum();choose=int(np.argmax(c['cue']@route));scores.append(dict(release=c['r'],leg=c['leg'],
            mode=choose,oracle=int(np.argmin(ms)),rmse=[float(np.sqrt(w@dev/w.sum())),float(np.sqrt(ms[choose])),float(np.sqrt(ms.min()))]))
    base,coef,gate,labels,trace=train(cases)
    np.savez_compressed(MODEL,single=base,mixture=coef,gate=gate,stride=rails[0],lower=rails[1],upper=rails[2])
    r=dict(protocol=_hash(PLAN),model=_hash(MODEL),sources=sources,releases=len(train_ids),receptions=len(cases),
           rows=sum(len(x['Y']) for x in cases),mode_counts=np.bincount(labels,minlength=MODES).tolist(),em=trace,
           held_out_release_action_rmse=np.median([x['rmse'] for x in scores],axis=0).tolist(),
           held_out_routed_vs_oracle=sum(x['mode']==x['oracle'] for x in scores),held_out_action_facts=scores,
           learned_reception_modes=[dict(release=c['r'],leg=c['leg'],mode=int(k)) for c,k in zip(cases,labels,strict=True)])
    _write(FIT,r);print('TT428 fit',len(cases),'paid movements,',r['rows'],'actions; modes',r['mode_counts'],
         'release-excluded single/gated/oracle RMSE',r['held_out_release_action_rmse'],flush=True);return r


class Reader(A.lesson.Carried):
    def __init__(self,role):
        self.role=role;super().__init__(BASE);self.plain=C.PhaseField();self.mem=history.Memory(self.home)
        with np.load(MODEL) as d:self.model={k:d[k] for k in d}
        self.policy_hash=digest_json([self.policy_hash,_hash(MODEL),role]);self.begin()
    def begin(self):
        super().begin();self.cue=Cue();self.mode=None;self.clk=0;self.choices=[]
        if hasattr(self,'mem'):self.mem.reset();self.plain.begin()
    def command(self,x,q,ref,stride,lo,hi):
        if not self.clk and any(not np.allclose(a,self.model[k],rtol=0,atol=2e-10) for a,k in zip((stride,lo,hi),('stride','lower','upper'),strict=True)):
            raise ValueError('Physical joint rails differ from the earned training frame')
        u,k,s=super().command(x,q,ref,stride,lo,hi);plain,_,_=self.plain.command(x,q,ref,stride,lo,hi)
        h=self.mem.observe(x,q,ref);v=self.cue.observe(x,s)
        if not self.cue.locked:self.mode=None
        if v:
            posterior=softmax(h[GATE_FEATURES]@self.model['gate']);self.mode=int(np.argmax(posterior))
            self.choices.append(dict(clock=self.clk,mode=self.mode if self.role=='mixture' else None,
                causal_mode_probabilities=posterior.tolist() if self.role=='mixture' else None))
        self.clk+=1
        if x is not None and s==-1:
            w=self.model['mixture'][self.mode] if self.role=='mixture' and self.mode is not None else self.model['single']
            desired=np.clip(plain[:5]+np.clip(h@w,-.75,.75),-.8,.8);u[:5]+=AUTHORITY*(desired-u[:5]);u=np.clip((np.clip(ref+stride*u,lo,hi)-ref)/stride,-.8,.8)
            self.calls['readout']+=1
            if self.role=='mixture' and self.mode is not None:self.calls[f'family_{self.mode}']+=1
        return u,k,s


@contextmanager
def context(p):
    with (patch.object(L,'seal',lambda:dict(full_active=p['decks']['mixed'])),patch.object(L,'ROOT',ROOT),patch.object(L,'N',N)):yield


def play(law,role):
    p=seal();fit();d=p['decks'][law];f=ROOT/f'{law}-{role}.json.gz';plan=ROOT/f'{law}-plan.json';r=Reader(role);judge=C.teacher.game
    if _read(plan)!=d:raise ValueError('Changed sealed fresh deck')
    if f.exists():
        previous=_read(f)
        if previous['cards']!=d['assessment'] or any(v['tt386']['policy_sha256']!=r.policy_hash for v in previous['rows']):raise ValueError('Changed recorded motor or physics')
        if len(previous['rows'])==N:return L.h.finished(f,N)
    loop=D.play(r)
    def act(*a,**kw):
        v=loop(*a,**kw);v['tt428']=dict(role=role,mode_readout=r.choices);return v
    with (patch.object(MP,'play',act),patch.object(MP,'DeepField',lambda *a,**kw:None)):
        if law=='wider':
            settings=Namespace(n=N,mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=f.exists())
            with (C.speed.enabled(),patch.object(C.core,'draw',A.wider.wider.STOCK_DRAW),patch.object(judge,'full',C.core),
                  patch.object(MP,'measured_launches',lambda _: {int(k):v for k,v in d['shots'].items()})):
                judge.evaluate(settings,A.lesson.SOURCE,plan,f,'full',D.Checkpoint)
        else:
            with context(p),patch.object(G,'ContinuePlayer',D.Checkpoint):D.benchmark.play(L.SOURCE,f,'mixed')
    t=L.h.finished(f,N);return t


def report():
    p=seal();learn=fit();out={}
    for law in p['decks']:
        states={};keys={};all_choices={}
        for role in ('single','mixture'):
            f=ROOT/f'{law}-{role}.json.gz';d=L.h.finished(f,N)
            if d['cards']!=p['decks'][law]['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] for r in d['rows']):raise ValueError('Not original physical teacher-free play')
            choices=[dict(id=r['shot']['id'],selected=r['tt428']['mode_readout'],reads=r['tt386']['readouts']) for r in d['rows']]
            with patch.object(C,'central_draw',A.wider.wider.STOCK_DRAW):
                if law=='wider':s,k=report_base.metrics(d)
                else:
                    points=[held.grade.tally(v,'wide') for v in d['rows']];k=[x.pop('exact_inputs') for x in points]
                    terminal=Counter(report_base.terminal(v,x) for v,x in zip(d['rows'],points,strict=True));counts=Counter();score=np.asarray([x['return_count'] for x in points]);u=score[:,0]
                    for x in points:counts.update(x['counts'])
                    s=dict(total=score.sum(0).tolist(),score=score.tolist(),median=float(np.median(u)),zero=int(sum(u==0)),at_least_five=int(sum(u>=5)),
                           at_least_ten=int(sum(u>=10)),maximum=int(max(u)),counts=dict(counts),terminal=dict(terminal),full=points)
            states[role]=dict(**s,tape_sha256=_hash(f),choices=choices);keys[role]=k;all_choices[role]=dict(Counter(str(v['mode']) for q in choices for v in q['selected']))
        exact=[]
        for c,k1,k2 in zip(p['decks'][law]['assessment'],keys['single'],keys['mixture'],strict=True):
            for k in sorted(k1.keys()&k2.keys()):
                a,b=k1[k],k2[k];exact.append(dict(id=c['id'],leg=k[0],sha=k[1],grade=[a['grade'],b['grade']],answered=[a['powered_answer'],b['powered_answer']]))
        diff=np.asarray(states['mixture']['score'])[:,0]-np.asarray(states['single']['score'])[:,0];rng=np.random.default_rng(SEED+1)
        pair=dict(better=int(sum(diff>0)),worse=int(sum(diff<0)),same=int(sum(diff==0)),mean=float(diff.mean()),
                  release_bootstrap95=np.quantile(rng.choice(diff,size=(10000,N),replace=True).mean(1),[.025,.975]).tolist())
        out[law]=dict(roles=states,exact=exact,paired=pair,choices=all_choices)
        print('TT428 true',law,[(k,v['total'],v['median'],v['at_least_five'],v['maximum']) for k,v in states.items()],pair,all_choices,flush=True)
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),learned=_hash(FIT),results=out))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('phase',choices=('seal','fit','mixed','wider','report','all'));a=p.parse_args();seal()
    if a.phase in ('all','fit'):fit()
    if a.phase in ('mixed','all'):
        for r in ('single','mixture'):play('mixed',r)
    if a.phase in ('wider','all'):
        for r in ('single','mixture'):play('wider',r)
    if a.phase in ('report','all'):report()

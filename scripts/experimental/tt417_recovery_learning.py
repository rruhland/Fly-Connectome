"""Learn inter-stroke feedback from paired actual powered returns, without an inbound edit."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt411_central_course as prior, tt411_course_report as grading
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt417_recovery_learning')
PLAN=ROOT/'protocol.json'
SUPPORT=ROOT/'attained.json'
FIT=ROOT/'fit.json'
lesson=prior.earlier
G,MP=lesson.G,lesson.MP
center=lesson.center
ENTRY=prior.ROOT/'practice-4-model.npz'
SOURCES=tuple(prior.ROOT/(x+'.json.gz') for x in prior.BLOCKS)
ROLES=('entry','damp','prepare')
N_TRAIN,N_HELD=12,16
SEED=417121226
DT=center.DT


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed frozen experiment sources')
        return p
    old=center.mixed.h.old.base.low.pool
    raw=old.measured_launches(G.FEEDS);_,_,used,deny,limits,_=old.reference.candidate_pool()
    if _read(prior.ROOT/'practice-4-credit.json')['to_model_sha256']!=_hash(ENTRY):raise ValueError('Wrong earned entrance pupil')
    for f in G.manifests(before=417):
        for z in G.fresh.records(_read(f)):
            j=z.get('id',z.get('release'))
            if isinstance(j,int):deny.add(j)
            used.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    rng=np.random.default_rng(SEED)
    choices=sorted((i for i in old.eligible(raw,deny,limits) if i%16 in (7,9)),key=lambda i:old.rotate(raw[i])['pos_x'])
    learn=[];assessment=[]
    for a in np.array_split(choices,4):
        j=rng.choice(a,7,replace=False).tolist();learn.extend(j[:3]);assessment.extend(j[3:])
    def rs():
        while (k:=int(rng.integers(1,2**30))) in used:continue
        used.add(k);return k
    def deck(xs):
        rng.shuffle(xs)
        return dict(assessment=[dict(old.card(j,'full',i,rs()),opening='random',profile='reach',reply_seed=rs()) for i,j in enumerate(xs)],
            shots={str(j):old.rotate(raw[j]) for j in xs},cap=G.CAP)
    ROOT.mkdir(parents=True,exist_ok=True)
    p=dict(decks={'practice':deck(learn),'held':deck(assessment)},seed=SEED, pins={str(v):_hash(v) for v in
        (Path(__file__),ENTRY,prior.PLAN,center.MODEL,center.PLAN,lesson.SOURCE,G.weights(lesson.SOURCE),G.FEEDS,*SOURCES)},
        experiment='Keep the exact same original inbound learner, body and central powered law. Compare standard recovery '
        'with rate-damped hold near the state already reached by the arm, or proprioceptive preparation toward physically '
        'attained earlier pay-producing readiness. Begin only after two forward optical packets beyond -1.30 m, following '
        'public inward approach, stop on first clear new inward packet or 62 controls. No next-shot prediction, hidden event, '
        'teacher, queued stroke or candidate simulation. All full points. Compare second receives only if exact first physical '
        'shot and subsequent native far receipt match. Fit the held one-step policy using only legal win/loss contrasts on those '
        'practice receipts. Frozen independent central panel with no preselection on actual properties of the ball received.')
    for stage,d in p['decks'].items():_write(ROOT/f'{stage}-plan.json',d)
    _write(PLAN,p);print('TT417 sealed',[(k,[q['id'] for q in v['assessment']]) for k,v in p['decks'].items()],flush=True)
    return p


def state(x,q,ref,rate):
    return np.r_[q[:5]/.33,(ref-q)[:5]/.18,np.clip(rate[:5],-4,4)/2.4,x[4:6]/np.array([1.3,1.7])]


class Cues:
    """Receives public ball packets only, independent of referee or opponent request."""
    def __init__(self):self.primed=False;self.forward=0;self.start=None
    def step(self,t,x):
        if x is not None and x[4]<-.9:
            self.forward=0;self.start=None
            if -1.72<x[1]<-.94:self.primed=True
        if self.start is not None and t-self.start>=62:self.start=None
        if self.primed and x is not None:
            self.forward=self.forward+1 if -1.30<x[1]<-.62 and x[4]>.9 else 0
            if self.forward>=2:
                self.primed=False;self.forward=0;self.start=t;return True
        return False


def attained():
    p=seal();pins={str(v):_hash(v) for v in SOURCES}
    if SUPPORT.exists():
        o=_read(SUPPORT)
        if o['source_hashes']!=pins or o['protocol']!=_hash(PLAN):raise ValueError('Changed practice observation prior')
        return o
    rows=[]
    for f in SOURCES:
        for r in _read(f)['rows']:
            body=r['tt408']['sensor'];visits=[]; cues=Cues()
            odds={o['prior_own']:o['invited'] for o in r['tt408']['consideration']}
            for t,v in enumerate(body):
                x=v['camera'];now=None if x is None else np.asarray(x)
                if cues.step(t,now):visits.append(t)
            for a,b in zip(r['placements']['delivered'],r['placements']['delivered'][1:]):
                if not a['near_landed'] or not b['near_landed'] or odds.get(b['leg']) is not False:continue
                begin,far,end=(z['time'] for z in (a['near_contact'],b['far_contact'],b['near_contact']))
                t=next((t for t in visits if begin<t*DT<far and body[t]['owner'] is None),None)
                n=next((i for i in range(t+1,len(body)) if far<i*DT<end and body[i]['owner'] is None and
                        body[i]['camera'] is not None and body[i]['camera'][4]<-.9 and -.52<body[i]['camera'][1]<-.24),None) if t else None
                if n is None:continue
                v=body[t];q=np.asarray(v['q']);rate=(q-np.asarray(body[t-1]['q']))/DT
                g=body[n];rows.append(dict(id=r['shot']['id'],leg=b['leg'],pair=[t,n],x=state(np.asarray(v['camera']),q,np.asarray(v['ref']),rate).tolist(),
                    target=g['q'][:5],target_rate=((np.asarray(g['q'][:5])-np.asarray(body[n-1]['q'][:5]))/DT).tolist()))
    if len({a['id'] for a in rows})<12:raise ValueError('Insufficient independently attained readiness states')
    o=dict(rows=rows,source_hashes=pins,protocol=_hash(PLAN))
    _write(SUPPORT,o);print('TT417 attained',len(rows),'prior legal readiness cases from',len({x['id'] for x in rows}),'old starts',flush=True);return o


class Recovery(lesson.Carried):
    def __init__(self,role):
        self.role=role;self.extra=[];self.fit=_read(FIT) if role=='learned' else None
        if self.fit and (self.fit['protocol']!=_hash(PLAN) or self.fit['support']!=_hash(SUPPORT)):
            raise ValueError('Changed fitted recovery or support')
        d=attained()['rows'];self.context=np.asarray([v['x'] for v in d]);self.goal=np.asarray([v['target'] for v in d]);self.goal_rate=np.asarray([v['target_rate'] for v in d]);self.groups=np.asarray([v['id'] for v in d]);
        self.extra_sha256=_hash(FIT) if self.fit else _hash(SUPPORT)
        super().__init__(ENTRY)

    def begin(self):
        super().begin();self.cue=Cues();self.extra=[];self.clock=0;self.last_q=None;self.active=None

    def choice(self,k):
        if not self.fit:return self.role
        scores=[]
        for action in ROLES[1:]:
            rows=self.fit['lessons'][action]
            if rows:
                a=np.asarray([r['context'] for r in rows]);v=np.asarray([r['difference'] for r in rows]);d=np.linalg.norm(a-k,axis=1)
                w=np.exp(-.5*(d/2.2)**2);scores.append(float((w@v+.40*v.mean())/(1.1+w.sum())))
            else:scores.append(-1.)
        # Keep recovery enabled for a real paired transfer test. Choose mode locally,
        # with cohort-wide evidence as a weak equal-scale prior and fixed tie handling.
        return ROLES[int(np.argmax(scores))+1]

    def target(self,k):
        d=np.linalg.norm(self.context-k,axis=1);i=np.argsort(d)[:12]
        _,g,n=np.unique(self.groups[i],return_inverse=True,return_counts=True)
        w=np.exp(-.5*(d[i]/max(1.05,d[i[5]]))**2)/np.sqrt(n[g]);w/=w.sum()
        return w@self.goal[i],w@self.goal_rate[i]

    def command(self,x,q,ref,stride,lower,upper):
        u,key,sgn=super().command(x,q,ref,stride,lower,upper)
        t=self.clock;self.clock+=1;rate=np.zeros_like(q) if self.last_q is None else (q-self.last_q)/DT;self.last_q=q.copy()
        if self.cue.step(t,x):
            k=state(x,q,ref,rate);choice=self.choice(k);q0=np.copy(q[:5]); target_rate=np.zeros(5);target=q0
            if choice=='prepare':
                g,target_rate=self.target(k);target=q0+np.clip(g-q0,-.40,.40)
            e=dict(tick=t,mode=choice,context=k.tolist(),target=target.tolist(),q=q.tolist(),first_changed=None,end_exclusive=None)
            self.extra.append(e);self.active=(e,target,target_rate)
        if self.active is not None:
            e,target,dq_target=self.active
            if self.cue.start!=e['tick']:
                e['end_exclusive']=t;self.active=None
            elif e['mode']!='entry':
                wanted=.21*(target-ref[:5])+.075*(target-q[:5])-.018*(rate[:5]-.25*dq_target)
                a=min(.86,(t-e['tick']+1)/5.)
                v=u.copy();v[:5]=(1-a)*v[:5]+a*np.clip(wanted/stride[:5],-.52,.52)
                sent=(np.clip(ref+stride*v,lower,upper)-ref)/stride
                if e['first_changed'] is None and max(abs(sent-u))>1e-8:e['first_changed']=t
                u=sent;self.calls['recovery_only']+=1
        return u,key,sgn


def play(stage,role):
    p=seal();d=p['decks'][stage];reader=Recovery(role);path=ROOT/f'{stage}-{role}.json.gz';plan=ROOT/f'{stage}-plan.json';judge=center.teacher.game
    if _read(plan)!=d:raise ValueError('Changed measured assignment')
    if path.exists() and any(r['tt417']['role']!=role or r['tt417']['extra_sha256']!=reader.extra_sha256 for r in _read(path)['rows']):
        raise ValueError('Existing row used a different actual reconstruction')
    def records(file):
        if Path(file)!=G.FEEDS:raise ValueError('Different measured source')
        return {int(k):v for k,v in d['shots'].items()}
    base=center.direct.play(reader)
    def wrap(*a,**kw):
        out=base(*a,**kw);out['tt417']=dict(role=role,extra_sha256=reader.extra_sha256,windows=reader.extra)
        if any(v['first_changed'] is not None and out['tt386']['sensor'][v['first_changed']][1][4]<.9 for v in reader.extra):
            raise ValueError('Recovery began on an inbound visual packet')
        return out
    n=len(d['assessment']);a=Namespace(n=n,mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=path.exists())
    with (center.speed.enabled(),patch.object(center.core,'draw',center.central_draw),patch.object(judge,'full',center.core),
          patch.object(MP,'measured_launches',records),patch.object(MP,'play',wrap),patch.object(MP,'DeepField',lambda *a,**kw:None)):
        judge.evaluate(a,lesson.SOURCE,plan,path,'full',center.direct.Checkpoint)
    trace=center.mixed.h.finished(path,n)
    if trace['cards']!=d['assessment'] or trace['plan_sha256']!=_hash(plan):raise ValueError('Incomplete or changed point panel')
    return trace


def next_receipt(left,right):
    i=left['shot']['id'];a,b=(d['placements']['delivered'] for d in (left,right));windows=right['tt417']['windows']
    first=next((x for x,(u,v) in enumerate(zip(left['actions'],right['actions'])) if not np.allclose(u,v,atol=1e-9,rtol=0.)),None)
    common=bool(a and b and arrival(left['events'],a[0])==arrival(right['events'],b[0]));opening_paid=[bool(x and x[0]['near_landed']) for x in (a,b)]
    if bool(a or b) and not common:raise ValueError('Recovery role changed first far delivery')
    # Require the actual first post-impact trace to be identical, not only the score.
    # Legal opening arrival, physical hit, paddle separation, and exit before the first changed command.
    outgoing=False
    if common and a[0]['near_contact'] and b[0]['near_contact']:
        hit=a[0]['near_contact'];t=hit['time']
        e,f=[next((x for x in r['events'] if x['kind']=='separation' and x.get('collider')=='learner_racket' and x['time']>=t),None) for r in (left,right)]
        outgoing=bool(e and e==f and a[0]['near_contact']==b[0]['near_contact'] and (first is None or e['time']<first*DT+1e-10))
        if not outgoing:raise ValueError(f'Recovery altered first actual arm contact or departure {i}')
    if opening_paid[0]!=opening_paid[1]:raise ValueError(f'Recovery changed first legal landing {i}')
    if first is not None and (not windows or windows[0]['first_changed']!=first):raise ValueError('First intervention not causal')
    same=bool(min(len(a),len(b))>1 and arrival(left['events'],a[1])==arrival(right['events'],b[1]))
    n=[bool(x[1]['near_landed']) if len(x)>1 else None for x in (a,b)]
    touch=[bool(x[1]['near_contact']) if len(x)>1 else None for x in (a,b)]
    return dict(id=i,first_changed=first,opening_same=common,first_departure_same=outgoing,opening_paid=opening_paid,
        second_present=[len(a)>1,len(b)>1],second_same=same,paid=n,touched=touch,
        second_arrival_sha256=arrival(right['events'],b[1]) if same else None,
        condition=windows[0]['context'] if windows else None,mode=windows[0]['mode'] if windows else None)


def compare(stage,roles):
    all_rows={r:center.mixed.h.finished(ROOT/f'{stage}-{r}.json.gz',N_TRAIN if stage=='practice' else N_HELD) for r in roles}
    folds={r:[next_receipt(x,y) for x,y in zip(all_rows['entry']['rows'],all_rows[r]['rows'],strict=True)] for r in roles if r!='entry'}
    out={r:grading.metrics(doc)[0] for r,doc in all_rows.items()};return all_rows,folds,out


def fit():
    r,p,out=compare('practice',ROLES)
    lessons={role:[dict(id=a['id'],context=a['condition'],difference=int(a['paid'][1])-int(a['paid'][0])) for a in rows
        if a['first_departure_same'] and a['second_same'] and a['condition'] is not None and a['first_changed'] is not None] for role,rows in p.items()}
    if not all(lessons.values()):raise ValueError('No physically executed matched receipts for estimating a recovery')
    o=dict(protocol=_hash(PLAN),support=_hash(SUPPORT),tapes={k:_hash(ROOT/f'practice-{k}.json.gz') for k in r},
           roles=out,paired=p,lessons=lessons)
    _write(FIT,o);print('TT417 matched practice rewards',{k:dict(Counter(a['difference'] for a in v)) for k,v in lessons.items()},flush=True)
    return o


def report():
    r,p,d=compare('held',('entry','learned'))
    delta=(np.asarray(d['learned']['score'])-np.asarray(d['entry']['score']))[:,0]
    o=dict(protocol=_hash(PLAN),fit=_hash(FIT),tapes={k:_hash(ROOT/f'held-{k}.json.gz') for k in r},
           results=d,paired=p,delta=delta.tolist(),wins=int(sum(delta>0)),losses=int(sum(delta<0)),ties=int(sum(delta==0)))
    _write(ROOT/'results.json',o)
    print('TT417 held',[(k,v['total'],v['median'],v['at_least_five'],v['at_least_ten']) for k,v in d.items()],
          'exact second',dict(Counter(tuple(a['paid']) for a in p['learned'] if a['second_same'])),flush=True)
    return o


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('phase',choices=('seal','practice','fit','held','report','all'));a=p.parse_args();seal();attained()
    if a.phase in ('practice','all'):
        for role in ROLES:play('practice',role)
    if a.phase in ('fit','all') and not FIT.exists():fit()
    if a.phase in ('held','all'):
        for role in ('entry','learned'):play('held',role)
    if a.phase in ('report','held','all'):report()

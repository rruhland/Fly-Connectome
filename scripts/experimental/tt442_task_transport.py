"""Transport acquired board changes through physically calibrated present joint response."""
from argparse import ArgumentParser
from pathlib import Path
from multiprocessing import Value,get_context
from time import process_time
from collections import Counter

import numpy as np

from . import tt442_task_effects as m, tt441_independent_receives as archived
from . import tt433_local_seed_learning as support
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt111_course_report import paired_delta

T=m.T;C,G,MP=T.C,T.G,T.MP
ROOT=m.ROOT; PLAN=ROOT/'protocol.json';OUT=ROOT/'physical-transport.json.gz'
D=Path('artifacts/tt441_independent_receives/held-empty.json.gz')
Z=m.z.SEED_MAP
SEED=4421203
STAGES=('base','copy','transport')
N_FULL=12
WORLD=None
BASE=None
MAP=None


def actual_key(row,j):
    P=row['placements']['delivered'];t0=j*MP.DT
    for o,next_ in zip(P,(*P[1:],None),strict=True):
        down=(o['near_contact'] or {}).get('time')
        if down is None:down=row['events'][-1]['time'] if next_ is None else next_['far_contact']['time']
        if o['far_contact']['time']<=t0<down:
            return o,down
    return None,None


def enrolled_sources():
    doc=_read(D)['rows'];F=m.Motion(_read(m.MODEL));z=[]
    for original in doc:
        o=original['placements']['delivered']
        for c in original['choices']:
            j=c['tick'];r=original['controls'][j];x,q,ref=r[1:4];ball,end=actual_key(original,j)
            if ball is None or x is None or end-j*MP.DT<.125:continue
            copy,y,d,weight,label=F.effects(x,q)
            pd=float(min(np.linalg.norm(q-a) for a in F.q))
            require=(not .65<=weight or np.linalg.norm(y/m.SCALES)<.09)
            if require:continue
            paid=bool(ball['near_landed']);answer=paid and ball['leg']+1<len(o)
            if paid and not answer:continue
            z.append(dict(id=original['id'],tick=j,leg=ball['leg'],fingerprint=C.mixed.h.arrival(original['events'],ball),
                          original_paid=paid,original_answer=answer,reference_y=x[1],optic_distance=d,
                          early_pose_distance_rad=pd,nearest_positive_effect=label))
    rows=[];seen=set()
    for paid in (False,True):
        c=sorted((w for w in z if w['original_paid']==paid),key=lambda a:(-(a['early_pose_distance_rad']>=.18),
                 -a['early_pose_distance_rad'],a['optic_distance'],a['id'],a['leg']))
        q=[]
        for x in c:
            if x['id'] in seen:continue
            seen.add(x['id']);q.append(x)
            if len(q)>=5:break
        if len(q)<4:raise ValueError('Too few disjoint supported outcomes for a balanced physical assay')
        rows+=q
    return rows


def reserve():
    ref=C.mixed.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for f in G.manifests(before=442):
        for q in G.fresh.records(_read(f)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    def fp(j):return digest_json({k:v for k,v in ref.rotate(raw[j]).items() if k!='id'})
    shape={fp(j) for j in deny if j in raw};a=[]
    for j in sorted(ref.eligible(raw,deny,bounds)):
        if j%16!=10 or fp(j) in shape:continue
        shape.add(fp(j));a.append(j)
    rng=np.random.default_rng(SEED)
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(x);return x
    cards=[dict(ref.card(j,'full',i,rs()),opening='random',profile='reach',reply_seed=rs())
           for i,j in enumerate(rng.permutation(a).tolist()[:96])]
    cards.sort(key=lambda s:C.central_draw(s,0)[0]);z=[]
    for p in np.array_split(np.arange(len(cards)),4):z+=[cards[i] for i in rng.choice(p,N_FULL//4,replace=False)]
    rng.shuffle(z);z=[dict(a,index=i) for i,a in enumerate(z)]
    return dict(assessment=z,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in z},cap=G.CAP)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed source or physical transport')
        return p
    rows=enrolled_sources();roots=reserve()
    p=dict(schema='tt442-achieved-effect-vs-joint-copy',same_reached_cases=rows,held=roots,
           design='Measure genuinely acquired winning-minus-fault motion over four control clocks in calibrated camera-frame '
                  'blade center and two normal coordinates, plus endpoint rate. At the same current public camera cue select a '
                  'continuous local average from those physical outcomes. Copy uses the same measured relative joint-rate correction '
                  'directly; transport uses the learned signed encoder response and optical blade Jacobian at the reached new posture. '
                  'Original G5 receives zero additional command. Same smooth support and current physical rails for each role. No '
                  'true impact estimate, no geometrically placed future target and no plans in the near controller.',
           practice='New to this fit, previously recorded actual G5 ordinary shots from distinct measured raw launches. Choose '
                    'five historical missed and five previous paid+answered controls if available, with earlier measured body novelty '
                    'prioritized. Every selected branch physically reissues the exact action prefix and preserves actual incoming '
                    'receipt. Observe actual calibration-labeled effects and legal powered answer on all attempted actions.',
           advancement='Open the separately preassigned 12 fresh natural points only if the same paired development cases show '
                       'a novel powered return for transport over both unchanged and copied, more genuine powered gains than '
                       'losses vs unchanged, and lower measured median standardized achieved effect error than copied on shared '
                       'eligible four-clock windows. No gain selection from held.',
           pins={str(k):_hash(k) for k in (Path(__file__),Path(m.__file__),m.MODEL,Z,D,archived.PLAN,T.PLAN,G.COURSE.OPTIC,C.core.ATLAS,G.FEEDS)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);_write(ROOT/'held-plan.json',roots)
    print('TT442 registered exact cases',[(q['id'],q['leg'],q['original_paid'],round(q['early_pose_distance_rad'],3)) for q in rows],flush=True)
    return p


class Actor(T.old.Feedback):
    def __init__(self,role,motion):
        self.role=role;self.motion=motion
        super().__init__(np.asarray(_read(Z)['weights']))
    def begin(self):
        super().begin()
        self.transport=[]
    def command(self,x,q,ref,stride,lower,upper):
        older=self.prev_q
        u,k,p=super().command(x,q,ref,stride,lower,upper)
        if (x is None or not self.latched or self.when is None or self.t-self.when>=35
            or not(-1.62<x[1]<-.64 and x[4]<-.90)):
            return u,k,p
        copy,des,d,w,source=self.motion.effects(x,q)
        if not w:return u,k,p
        lo=np.maximum(-.58,np.maximum(-.80-u[:5],(lower[:5]-ref[:5])/stride[:5]-u[:5]))
        hi=np.minimum(.58,np.minimum(.80-u[:5],(upper[:5]-ref[:5])/stride[:5]-u[:5]))
        if self.role=='base':move=np.zeros(5)
        elif self.role=='copy':move=np.clip(copy,lo,hi)
        else:move=self.motion.convert(q,older,ref,self.home,u[:5],des,copy,lo,hi)
        out=u.copy();out[:5]+=move
        self.transport.append(dict(tick=self.t,goal=des.tolist(),requested_joint=copy.tolist(),
                                   issued_increment=move.tolist(),distance=d,strength=w,nearest=source))
        return out,k,p


def wrap(cores,counter):
    global WORLD,BASE,MAP
    T.world_init(cores,counter);WORLD=T.WORLD
    BASE={r['id']:r for r in _read(D)['rows']};MAP=m.Motion(_read(m.MODEL))
    return seal()


def incoming_prefix(case,doc):
    a,r=WORLD[:2];cam,rig,stride,lo,hi=r
    c=doc['placements']['card']
    S=_read(archived.PLAN)['decks']['held']['shots'];shot=S[str(c['id'])]
    a.launch(shot,card=c);a.partner.reset(seed=c['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    h=Actor('base',MAP);ref=h.home.copy()
    for tick,w in enumerate(doc['controls'][:case['tick']+1]):
        q=a.joints.copy();x=MP.observed(eye,tick,cam.capture() if tick%2==0 else None,q)
        if not np.array_equal(q,w[2]) or not np.allclose(ref,w[3],atol=1e-11,rtol=0.) or (x is None)!=(w[1] is None) or x is not None and not np.allclose(x,w[1],rtol=0.,atol=1e-10):
            raise ValueError('A new posture was not physically restored to its original public measurement')
        if tick==case['tick']:
            state=dict(support.physical_state(h),t=tick,q_previous=h.prev_q)
            return support.batch.Snapshot(a,eye,rig,dict(tick=tick,x=x.copy(),q=q,ref=ref.copy(),state=state))
        u,_,_=h.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(u,w[4]):raise ValueError('Base motor support altered before the experimental branch')
        step=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        if step[2] or step[3]:raise ValueError('Prespecified physical cue was after the end')
    raise ValueError('Missing assigned decision clock')


def brief(case,b,role):
    a,r=WORLD[:2];cam,rig,stride,lo,hi=r;e,s=b.restore(a,rig);p=Actor(role,MAP)
    p.restore(s['state']);R=s['ref'].copy()
    commands=[];start=s['tick'];j=case['leg'];old=len(a.events);stop='bounded'
    for t in range(start,start+145):
        if t==start:q,x=s['q'],s['x']
        else:q=a.joints.copy();x=MP.observed(e,t,cam.capture() if t%2==0 else None,q)
        u,_,_=p.command(x,q,R,stride,lo,hi)
        commands.append([t,None if x is None else x.tolist(),q.tolist(),R.tolist(),u.tolist()])
        z=a.exchange(u,MP.FAR_COMMAND);R=np.clip(R+u*stride,lo,hi)
        if any(e['kind']=='point' for e in z[-1]['events']):stop='point';break
        if any(e['kind']=='legal_return' and e['side']==-1 for e in z[-1]['events']) and len(a.point_placements()['delivered'])>=j+2:
            stop='powered';break
        if z[2] or z[3]:break
    d={v['leg']:v for v in a.point_placements()['delivered']};cal=d[j]
    sha=C.mixed.h.arrival(a.events,cal)
    if sha!=case['fingerprint']:raise ValueError('No matched actual flight in branch')
    return dict(role=role,tape=commands,edits=p.transport,events=a.events[old:],receipt=cal,stop=stop,arrival=sha,
                paid=bool(cal['near_landed']),answer=bool(cal['near_landed'] and j+1 in d))


def witness(c):
    d=BASE[c['id']];a=process_time();b=incoming_prefix(c,d)
    cases=[brief(c,b,role) for role in STAGES]
    if (cases[0]['paid'],cases[0]['answer'])!=(c['original_paid'],c['original_answer']):
        raise ValueError('Matched unmodified actual grade did not reproduce archival fact')
    i=c['tick'];q=cases[0]['tape']
    if [a[4] for a in q]!=[a[4] for a in d['controls'][i:i+len(q)]]:
        raise ValueError('Identical probe role altered reference physical action')
    return dict(case=c,native=cases,practice_cpu_s=process_time()-a)


def run(cores):
    p=seal();doc=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if doc['protocol']!=_hash(PLAN):raise ValueError('Mismatched exact branch resume')
    done={int(r['case']['id']):r for r in doc['rows']};r=p['same_reached_cases']
    a=[q for q in r if q['id'] not in done];ctx=get_context('spawn')
    if not a:return doc
    with ctx.Pool(len(cores),initializer=wrap,initargs=(tuple(cores),ctx.Value('i',0))) as W:
        for x in W.imap_unordered(witness,a,chunksize=1):
            c=x['case'];done[c['id']]=x;doc['rows']=[done[q['id']] for q in r if q['id'] in done]
            _write(OUT,doc);print('TT442 matched',c['id'],c['leg'],[(v['role'],v['paid'],v['answer']) for v in x['native']],flush=True)
    return doc


def measured(a):
    c=a['case'];s=a['native'];M=m.Motion(_read(m.MODEL))
    pub=[{r[0]:r for r in x['tape']} for x in s];out=[]
    native_end=min(((r['receipt']['near_contact'] or {}).get('time') or float('inf')) for r in s)
    for i in range(c['tick'],c['tick']+28,2):
        h=range(i,i+m.H+1)
        if i+m.H>native_end/MP.DT or any(any(j not in d for j in h) for d in pub):continue
        x=pub[0][i][1];v=pub[0][i+m.H][1];q=pub[0][i][2]
        if x is None or v is None or not(-1.55<x[1]<-.64 and x[4]<-.9 and v[4]<-.7 and v[1]>-1.64):continue
        _,T0,d,g,label=M.effects(x,q)
        if not g or np.linalg.norm(T0/m.SCALES)<.09:continue
        x=[m.pose(M.mapper,[d[t][2] for t in h]) for d in pub];r=[]
        for y in x[1:]:
            D=y-x[0]
            v=np.r_[(D[-1]-D[0])*3/m.H,(D[-1]-D[-3])*(3/2)]
            r.append(dict(achieved=v.tolist(),error=float(np.linalg.norm((T0-v)/m.SCALES)),
                          alignment=float(v@T0/max(1e-9,np.linalg.norm(v)*np.linalg.norm(T0)))))
        out.append(dict(clock=i,target=T0.tolist(),same_reached_body_novelty_rad=c['early_pose_distance_rad'],
                        copy=r[0],transport=r[1]))
    return out


def grade():
    d=_read(OUT);p=seal();seen=Counter();ledger=[]
    if len(d['rows'])!=len(p['same_reached_cases']) or d['protocol']!=_hash(PLAN):raise ValueError('Need all exact attempted routes')
    error=[[],[]];novel=[[],[]]
    for x in d['rows']:
        c=x['case'];p,q,r=x['native'];roles=(p,q,r)
        e=measured(x)
        for f in e:
            vals=[f[k]['error'] for k in STAGES[1:]]
            for i,v in enumerate(vals):
                error[i].append(v)
                if c['early_pose_distance_rad']>=.18:novel[i].append(v)
        seen.update(dict(checked_cases=1,case_with_measured_effect=bool(e),shared_control_windows=len(e),
                         base_power=p['answer'],copied_power=q['answer'],transported_power=r['answer'],
                         both_gain=r['answer'] and not q['answer'] and not p['answer'],
                         newly_powered=r['answer'] and not p['answer'],lost_power=p['answer'] and not r['answer'],
                         lost_paid=p['paid'] and not r['paid'],physical_body_distinct=c['early_pose_distance_rad']>=.18))
        for v in roles:seen[v['role']+'_bounded']+=v['stop']=='bounded'
        ledger.append(dict(id=c['id'],case=c,scores=[[a['paid'],a['answer']] for a in roles],effect=e))
    med=lambda x:[float(np.median(t)) if t else None for t in x]
    a,b=med(error);up=bool(a is not None and b is not None and b<a and seen['both_gain'] and seen['newly_powered']>seen['lost_power'])
    out=dict(protocol=_hash(PLAN),practice_sha256=_hash(OUT),counts=dict(seen),case=ledger,
             median_task_error=med(error),distinct_median_task_error=med(novel),independent_points_open=up)
    _write(ROOT/'results.json',out);print('TT442 local physical grade',dict(seen),med(error),med(novel),'advance',up,flush=True);return out


def full(role,core):
    p=seal();data=_read(ROOT/'results.json')
    if not data['independent_points_open']:return None
    T.world_init([core],Value('i',0));a,res,*_=T.WORLD
    p0=Actor(role,m.Motion(_read(m.MODEL)));cam,rig,stride,lo,hi=res
    f=ROOT/f'held-{role}.json.gz';z=_read(f) if f.exists() else dict(protocol=_hash(PLAN),role=role,rows=[])
    deck=p['held']
    if z['protocol']!=_hash(PLAN) or [r['id'] for r in z['rows']]!=[c['id'] for c in deck['assessment'][:len(z['rows'])]]:
        raise ValueError('The independent held start changed')
    for c in deck['assessment'][len(z['rows']):]:
        shot=deck['shots'][str(c['id'])];a.launch(shot,card=c);a.partner.reset(seed=c['seed']);p0.begin()
        E=MP.Vision(rig,a.control_dt,raw=True);E.eye=MP.LearnedOptics(E.eye,G.COURSE.OPTIC)
        ref=p0.home.copy();u=[]
        for tick in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(E,tick,cam.capture() if tick%2==0 else None,q)
            x0,_,_=p0.command(x,q,ref,stride,lo,hi);u.append(x0.tolist());ref=np.clip(ref+x0*stride,lo,hi)
            d=a.exchange(x0,MP.FAR_COMMAND)
            if d[2] or d[3]:break
        if a.events[-1]['kind']!='point':raise ValueError('Unfinished full native physical point')
        P=a.point_placements();S=MP.audit(a.events,opening_side=1)
        z['rows'].append(dict(id=c['id'],score=S,events=a.events,placements=P,actions=u,edits=p0.transport))
        _write(f,z)
        print(role,c['id'],S['learner'],S['opponent'],flush=True)
    return z


def held_report():
    d={k:_read(ROOT/f'held-{k}.json.gz')['rows'] for k in STAGES};p=seal();a={}
    for k,rs in d.items():
        if [x['id'] for x in rs]!=[x['id'] for x in p['held']['assessment']]:raise ValueError('Missing actual planned fully graded points')
        own=[r['score']['learner'] for r in rs];far=[r['score']['opponent'] for r in rs];ct=Counter()
        for r in rs:
            x={p['leg'] for p in r['placements']['delivered']}
            ct['powered']+=sum(p['near_landed'] and p['leg']+1 in x for p in r['placements']['delivered'])
            req=r['placements']['requested']
            for j,t0 in enumerate(req):
                if t0['leg'] in x:continue
                t1=req[j+1]['time_s'] if j+1<len(req) else float('inf')
                did=any(e['kind']=='legal_return' and e['side']==1 and t0['time_s']<=e['time']<t1 for e in r['events'])
                ct['eligible_far_failure' if did else 'no_legal_feed']+=1
        a[k]=dict(own=own,far=far,zero=own.count(0),med=float(np.median(own)),five=sum(i>=5 for i in own),counts=dict(ct))
    pair={k:paired_delta(np.array(a['transport']['own'])-a[k]['own']) for k in ('copy','base')}
    _write(ROOT/'held-results.json',dict(native=a,transport_vs=pair,plan=_hash(PLAN)));return a


if __name__=='__main__':
    pa=ArgumentParser(description=__doc__);pa.add_argument('run',choices=('seal','acquire','grade','held-report',*STAGES))
    pa.add_argument('--cores',type=int,nargs='+',default=[2,4]);s=pa.parse_args()
    if s.run=='seal':seal()
    elif s.run=='acquire':run(s.cores)
    elif s.run=='grade':grade()
    elif s.run=='held-report':held_report()
    else:full(s.run,s.cores[0])

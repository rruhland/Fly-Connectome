"""Physically pair a teacher's body-state corrections, then test one direct pupil."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt416_intent_practice as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt422_paired_body_feedback')
PLAN=ROOT/'protocol.json'
ACQ=ROOT/'acquisition.json.gz'
MODEL=ROOT/'feedback.npz'
FIT=ROOT/'fit.json'
G,MP,L=t.G,t.MP,t.L
BASE=t.ORIGIN
SOURCES=t.TEACHER_SOURCES
SEED=422021226
N=16
DOSES=(0,-1,1)
DEPTH=-.27
DT=MP.DT
BODY=np.r_[np.full(5,.14),np.full(5,.12),np.full(5,1.9)]
OPT=np.array([.19,.15,.125,1.06,1.20,1.55])
DIRS=np.array([[1,0,0,0,0],[0,.87,-.50,0,0],[0,.25,.70,-.67,0],
               [0,0,.22,.92,.32],[.25,0,0,.19,.95],[.67,.35,-.65,.04,0]])
SHOCK=.30*np.array([.65,1.,1.,.65])


def marks(docs):
    by=defaultdict(list)
    for si,doc in enumerate(docs):
        for j,(card,r) in enumerate(zip(doc['cards'],doc['rows'],strict=True)):
            for o in r['placements']['delivered']:
                a,b=o['far_contact']['time'],o['near_bounce'];side=o['receive_line'];src=r['tt406']['sensor'];hit=o['near_contact']
                if side is None:continue
                sep=next(e['time'] for e in r['events'] if e.get('collider')=='rival_racket' and a<=e['time']<=b['time'])
                p=next((v for v in src if v['tick']*DT>=sep and v['owner'] is None and v['x'] is not None and
                        -.63<v['x'][1]<DEPTH and v['x'][4]<-.9),None)
                if p is None or hit and (p['tick']+11)*DT>=hit['time']:continue
                lateral=side['xyz'][0];g=('left' if lateral<-.15 else 'right' if lateral>.15 else 'middle')
                by[g].append(dict(source=si,index=j,id=card['id'],leg=o['leg'],tick=p['tick'],old_paid=bool(o['near_landed']),
                    bucket=g,actual_arrival=L.h.arrival(r['events'],o),far_strike_time_s=a,native_bounce=b))
    return by


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Scheduled data/model changed')
        return p
    docs=[_read(f) for f in SOURCES];slots=marks(docs);rng=np.random.default_rng(SEED);chosen=[];occupied=set()
    for lane in ('left','middle','right'):
        for is_paid,target in ((True,3),(False,2)):
            a=[v for v in slots[lane] if v['old_paid']==is_paid];rng.shuffle(a)
            for c in a:
                if c['id'] in occupied:continue
                chosen.append(dict(c,direction=len(chosen)%len(DIRS)));occupied.add(c['id']);target-=1
                if not target:break
    if len(chosen)<12:raise ValueError('Insufficient source diversity for paired calibration')
    src=L.h.old.base.low.pool;raw=src.measured_launches(G.FEEDS);_,_,seeds,deny,bounds,_=src.reference.candidate_pool()
    for f in G.manifests(before=422):
        for v in G.fresh.records(_read(f)):
            i=v.get('id',v.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    deny.update(q['id'] for doc in docs for q in doc['cards'])
    key=lambda i:digest_json({k:v for k,v in src.rotate(raw[i]).items() if k!='id'})
    seen={key(j) for j in deny if j in raw};available=[]
    for i in sorted(src.eligible(raw,deny,bounds),key=lambda j:src.rotate(raw[j])['pos_x']):
        if i%16==3 and key(i) not in seen:available.append(i);seen.add(key(i))
    ids=[int(i) for q in np.array_split(available,4) for i in rng.choice(q,N//4,replace=False)];rng.shuffle(ids)
    def seed():
        while (j:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(j);return j
    deck=dict(assessment=[dict(src.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)],
              shots={str(i):src.rotate(raw[i]) for i in ids},cap=G.CAP)
    ROOT.mkdir(parents=True,exist_ok=True);d=ROOT/'held-context'; d.mkdir(exist_ok=True)
    p=dict(schema='tt422-paired-supervisor-body-feedback',seed=SEED,roster=chosen,decks={'held':deck},fresh_residue_mod16=3,
           old_eligible={k:len(v) for k,v in slots.items()},pins={str(f):_hash(f) for f in (Path(__file__),Path(t.__file__),
            Path(t.batch.__file__),BASE,t.SOURCE,G.weights(t.SOURCE),G.FEEDS,G.COURSE.OPTIC,L.PLAN,*SOURCES)},
           training='Three actual native branches per attained pre-teacher student state. Until four controls, use frozen '
                    'incumbent direct feedback with zero or balanced bounded offsets over an assigned body direction. The real same '
                    'ordinary frozen teacher starts on the resulting body, never sees hidden physics, and receives no further '
                    'perturbation. Only same actual incoming paid-and-powered trajectories supply lesson labels. Preserve every failure. '
                    'Fit a direct signed-command anchor field using public optics, q, own reference and encoder differences, '
                    'and local corrections inferred from the actual paired motor-state/action changes of physically successful responses.',
           assessment='Sixteen independent full mixed physical TT381 points paired against original TT412, fixed seeds and hardware. '
                    'One command from live public feedback each tick; no teacher, goal choice, future tape or learner simulator. '
                    'Compare actual legal counts, medians, >=5, >=10, physical matched openings and all failures without tuning.')
    _write(d/'active-plan.json',deck);_write(PLAN,p)
    print('TT422 sealed',[(v['id'],v['leg'],v['bucket'],v['old_paid']) for v in chosen], 'fresh',ids,'unused eligible',len(available),flush=True)
    return p


def physical_suffix(a,res,eye,s,teacher,trail,shock):
    cam,rig,stride,lo,hi=res;initial=s['t'];ref=s['ref'].copy();before=len(a.events);cut=s['case'];j0=cut['leg']
    student=t.direct_center.Carried(BASE)
    history=trail[max(0,initial-13):initial];early=[]
    student.begin();teacher.begin();teacher.next=initial+len(SHOCK)
    for j,p in enumerate(history):
        q0,r0=np.asarray(p['q']),np.asarray(p['ref']);x0=None if p['x'] is None else np.asarray(p['x'])
        student.command(x0,q0,r0,stride,lo,hi);teacher.engine.propagate(j,q0,r0)
    if history:teacher.engine.previous=np.asarray(history[-1]['q'])
    rows=[];stereo=[];paid=False;answered=False;stop='bound'
    for k in range(initial,initial+t.LIMIT):
        q,x=(s['q'],s['x']) if k==initial else (a.joints.copy(),None)
        if k!=initial:
            frames=cam.capture() if k%2==0 else None
            x=MP.observed(eye,k,frames,q)
            if frames is not None:stereo.append([k,t.readball(frames,rig)])
        u,_,_=student.command(x,q,ref,stride,lo,hi)
        if k<initial+len(SHOCK):
            m=k-initial;v=u.copy();v[:5]=np.clip(v[:5]+SHOCK[m]*shock,-.8,.8)
            teacher.engine.propagate(k,q,ref.copy());goal=ref+stride*v
        elif not paid:
            goal=np.asarray(teacher.step(k,eye.eye,x,q,ref,ref+stride*u))
        else:goal=ref+stride*u
        uv=t.raw.wire(goal,ref,stride,lo,hi); action=a.exchange(uv,MP.FAR_COMMAND)
        rows.append([k,None if x is None else x.tolist(),q.tolist(),ref.tolist(),uv.tolist()]);ref=np.clip(ref+stride*uv,lo,hi)
        if not paid and any(e['kind']=='legal_return' and e['side']==1 for e in action[-1]['events']):
            paid=any(o['leg']==j0 and o['near_landed'] for o in a.point_placements()['delivered'])
        if paid and any(o['leg']==j0+1 for o in a.point_placements()['delivered']):answered=True;stop='actual-powered';break
        if action[2] or action[3]:stop='native-end';break
    o=next((v for v in a.point_placements()['delivered'] if v['leg']==j0),None)
    actual=L.h.arrival(a.events,o) if o else None
    events=a.events[before:];departure=t.optical.describe(stereo,initial)
    return dict(arrival=actual,matches_source=actual==cut['actual_arrival'],physical_touch=bool(o and o['near_contact']),
                paid=paid,powered_answer=answered,stop=stop,terminal=events[-1] if events else None,
                contact_time=o['near_contact']['time'] if o and o['near_contact'] else None,observed_departure=departure,
                controls=rows,native_event_sha256=digest_json(events),standalone_window=False)


def acquire():
    p=seal();docs=[_read(q) for q in SOURCES];a0=_read(ACQ) if ACQ.exists() else dict(protocol=_hash(PLAN),rows=[])
    if a0['protocol']!=_hash(PLAN) or [v['cut'] for v in a0['rows']]!=p['roster'][:len(a0['rows'])]:raise ValueError('Physical acquisition not the planned prefix')
    if len(a0['rows'])==len(p['roster']):return a0
    with t.batch.resources('mixed',docs[0]['ready']) as (a,res,field):
        teacher=t.person(field)
        try:
            for v in p['roster'][len(a0['rows']):]:
                d=docs[v['source']];j=v['index'];r=d['rows'][j];start=process_time()
                with patch.object(t.batch,'public_at',t.history):
                    state=t.batch.prepare(a,res,d['cards'][j],r,dict(v,role='mixed'),[v])[v['tick']]
                modes=[]
                for z in DOSES:
                    eye,s=state.restore(a,res[1]);m=physical_suffix(a,res,eye,s,teacher,r['tt406']['sensor'],z*DIRS[v['direction']]);modes.append(dict(dose=z,**m))
                a0['rows'].append(dict(cut=v,variants=modes,cpu_s=process_time()-start));_write(ACQ,a0)
                print('TT422 actual',v['id'],v['leg'],[(m['matches_source'],m['paid'],m['powered_answer']) for m in modes],flush=True)
        finally:teacher.close()
    return a0


class Sense:
    def __init__(self):self.previous=None;self.visible=None;self.age=99
    def __call__(self,x,q,ref):
        tickrate=np.zeros(5) if self.previous is None else (q[:5]-self.previous)/DT;self.previous=q[:5].copy()
        if x is not None:self.visible=np.asarray(x).copy();self.age=0
        else:self.age+=1
        y=None if self.visible is None or self.age>5 else self.visible.copy()
        if y is None or y[4]>-.9:return None,None
        dt=DT*self.age;y[:3]+=dt*y[3:];y[2]-=4.90*dt*dt;y[5]-=9.81*dt
        if not -1.80<y[1]<-.11:return None,None
        return np.r_[y/OPT,self.age*.18], np.r_[q[:5],(ref-q)[:5],tickrate]/BODY


def stream(rows):
    s=Sense();out={}
    for t0,x,q,ref,u in rows:
        x,b=s(x,np.asarray(q),np.asarray(ref))
        if x is not None:out[t0]=(x,b,np.asarray(u)[:5])
    return out


def fit():
    p=seal();a=_read(ACQ)
    if FIT.exists():
        r=_read(FIT)
        if r['protocol']!=_hash(PLAN) or r['acquisition']!=_hash(ACQ) or _hash(MODEL)!=r['model']:raise ValueError('Changed physical training')
        return r
    if len(a['rows'])!=len(p['roster']):raise ValueError('Only complete physical acquisition can teach')
    n=Counter();records=[];anchors=[];diff=[];at=0
    for result in a['rows']:
        c=result['cut']; nominal=result['variants'][0]; cache={};label=[]
        for m in result['variants']:
            n['real_issued_branch']+=1;n['same_native_arrival']+=m['matches_source'];n['paid_powered']+=m['paid'] and m['powered_answer']
            q=stream(m['controls']);qualified=m['matches_source'] and m['paid'] and m['powered_answer'] and m['contact_time'] is not None
            good={j:v for j,v in q.items() if j>=c['tick']+len(SHOCK) and j*DT<m['contact_time']+1e-10} if qualified else {}
            cache[m['dose']]=good
            # Use the actual ordinary tutor action from each genuinely earned state, including perturbed states.
            anchors.extend((x,b,u,c['id']) for x,b,u in good.values())
            label.append(dict(dose=m['dose'],score=bool(qualified),rows=len(good)))
        nom=cache[0];g=[]
        for h in DOSES[1:]:
            alt=cache[h]
            for j in sorted(nom.keys()&alt.keys()):
                x,b,u=nom[j];xx,bb,uu=alt[j]
                if np.linalg.norm(x[:6]-xx[:6])>.27:continue
                dr=bb-b
                if np.linalg.norm(dr)<.06:continue
                g.append((x,dr,uu-u,c['id']))
        diff.extend(g);at+=bool(g);records.append(dict(id=c['id'],variants=label,paired_label_count=len(g)))
    if len(anchors)<75 or at<4 or len(diff)<30:raise ValueError(f'Paired physical feedback lacks independently successful support: {at}, {len(diff)}')
    o,b,u,r=map(np.asarray,zip(*anchors,strict=True));x,dx,du,idiff=map(np.asarray,zip(*diff,strict=True))
    # Learn the differential action map from different attained bodies on the same input, not across unmatched balls.
    np.savez_compressed(MODEL,opt=o,body=b,action=u,groups=r,pair_opt=x,pair_dx=dx,pair_du=du,pair_id=idiff)
    report=dict(protocol=_hash(PLAN),acquisition=_hash(ACQ),model=_hash(MODEL),branches=dict(n),training=records,
                real_earned_anchor_rows=len(o),paired_feedback_rows=len(dx),independent_feedback_releases=at)
    _write(FIT,report);print('TT422 fit',len(o),'nominal/offset acquired labels and',len(dx),'real contrasts from',at,'sources',flush=True)
    return report


class Reader:
    def __init__(self,trt):
        self.trt=trt;self.p=t.direct_center.Carried(BASE);self.policy_hash=_hash(MODEL if trt else BASE)
        if trt:
            with np.load(MODEL) as d:self.data={k:d[k] for k in d}
            self.anchors=cKDTree(self.data['opt']);self.changes=cKDTree(self.data['pair_opt'])
        self.begin()
    def begin(self):
        self.p.begin();self.s=Sense();self.calls=Counter();self.dist=[]
    @staticmethod
    def weights(d,k):
        _,g,n=np.unique(k,return_inverse=True,return_counts=True)
        return np.exp(-.5*(d/max(.60,float(d[min(9,len(d)-1)])))**2)/np.sqrt(n[g])
    def command(self,x,q,ref,stride,lo,hi):
        base,tag,sgn=self.p.command(x,q,ref,stride,lo,hi)
        a,b=self.s(x,q,ref)
        if not self.trt or a is None:return base,tag,sgn
        m=self.data;v,i=self.anchors.query(a,k=34);b0=m['body'][i];score=v+.065*np.linalg.norm(b0-b,axis=1)
        best=int(np.argmin(score));self.dist.append(float(v[best]))
        if v[best]>2.75:return base,tag,sgn
        A=m['action'][i];w=self.weights(v,m['groups'][i]);w*=np.exp(-.38*np.sum((A-A[best])**2,axis=1));w/=w.sum()
        b0=w@b0;u0=w@A
        ds,js=self.changes.query(a,k=min(96,len(m['pair_id'])));wa=self.weights(np.atleast_1d(ds),m['pair_id'][js]);wa/=wa.sum()
        pv=m['pair_dx'][js];dy=m['pair_du'][js];W=np.linalg.solve(pv.T@(wa[:,None]*pv)+.085*np.eye(len(b)),pv.T@(wa[:,None]*dy))
        goal=u0+np.clip((b-b0)@W,-.38,.38)
        mix=float(.80*np.clip((2.75-v[best])/1.55,0.,1.))
        final=base.copy();final[:5]+=mix*np.clip(goal-base[:5],-.65,.65);final=np.clip(final,-.8,.8)
        v=(np.clip(ref+stride*final,lo,hi)-ref)/stride
        self.calls['feedback_read']+=1;self.calls['changed']+=int(max(abs(v-base))>.025)
        return v,a,sgn


@contextmanager
def deploy(p):
    d=p['decks']['held'];r=ROOT/'held-context'
    if _read(r/'active-plan.json')!=d:raise ValueError('Changed fresh physical roster')
    with patch.object(L,'seal',lambda:dict(full_active=d)),patch.object(L,'ROOT',r),patch.object(L,'N',N):yield


def play(role):
    p=seal();f=fit();reader=Reader(role=='feedback');path=ROOT/f'held-{role}.json.gz';bench=t.direct_center.center.direct
    if path.exists() and any(q['tt386']['policy_sha256']!=reader.policy_hash for q in _read(path)['rows']):raise ValueError('Changed acting joint policy')
    with (deploy(p),patch.object(MP,'play',bench.play(reader)),patch.object(MP,'DeepField',lambda *a,**k:None),
          patch.object(G,'ContinuePlayer',bench.Checkpoint)):
        bench.benchmark.play(t.SOURCE,path,'mixed')
    return L.h.finished(path,N)


def report():
    p=seal();f=fit();z={k:L.h.finished(ROOT/f'held-{k}.json.gz',N) for k in ('entry','feedback')};s={};q={}
    for k,d in z.items():
        r=d['rows'];paid=np.asarray([v['score']['learner'] for v in r]);far=np.asarray([v['score']['opponent'] for v in r]);scores=Counter();q[k]=[]
        if d['cards']!=p['decks']['held']['assessment'] or any(j['searches'] or j['tt386']['candidate_rollouts'] or j['tt386']['runtime_training_only_observer'] for j in r):raise ValueError('Held actor not the direct camera-only pupil')
        for v in r:
            g=t.direct_center.physical.tally(v,'wide');q[k].append(g.pop('exact_inputs'));scores.update(g['counts'])
        s[k]=dict(paid=paid.tolist(),far=far.tolist(),total=[int(sum(paid)),int(sum(far))],median=float(np.median(paid)),
            at_least_five=int(sum(paid>=5)),at_least_ten=int(sum(paid>=10)),zero=int(sum(paid==0)),maximum=int(max(paid)),physical=dict(scores),
            changed_ticks=sum(v['tt386']['readouts'].get('changed',0) for v in r))
    pairs=[]
    for c,a,b,u,v in zip(p['decks']['held']['assessment'],z['entry']['rows'],z['feedback']['rows'],q['entry'],q['feedback'],strict=True):
        exact=[dict(leg=int(key[0]),incoming=key[1],grades=[u[key]['grade'],v[key]['grade']],powered=[u[key]['powered_answer'],v[key]['powered_answer']]) for key in sorted(u.keys()&v.keys())]
        pairs.append(dict(id=c['id'],exact=exact,score=[a['score']['learner'],b['score']['learner']],ends=[a['events'][-1],b['events'][-1]]))
    d=np.asarray(s['feedback']['paid'])-np.asarray(s['entry']['paid']);eps=np.random.default_rng(SEED+1)
    result=dict(protocol=_hash(PLAN),fit=_hash(FIT),actual_training=f,held=s,paired=pairs,grown=int(sum(d>0)),shrunk=int(sum(d<0)),ties=int(sum(d==0)),
                mean=float(d.mean()),bootstrap95=np.quantile(eps.choice(d,size=(10000,len(d)),replace=True).mean(1),[.025,.975]).tolist())
    _write(ROOT/'results.json',result);print('TT422 held',s,'paired',result['grown'],result['shrunk'],result['ties'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('phase',choices=('seal','acquire','fit','entry','feedback','report','all'));a=p.parse_args();seal()
    if a.phase in ('acquire','all'):acquire()
    if a.phase in ('fit','all'):fit()
    if a.phase in ('entry','all'):play('entry')
    if a.phase in ('feedback','all'):play('feedback')
    if a.phase in ('report','all'):report()

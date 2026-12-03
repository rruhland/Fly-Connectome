"""Acquire a broad signed actuator advantage field from real wins, losses and controlled development."""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt426_achieved_history as host, tt416_intent_practice as source
from . import tt399_central_report as official, tt411_course_report as terminals
from .tt258_matched_receives import arrival
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt449_advantage_field')
PLAN=ROOT/'protocol.json'
ARCHIVE=ROOT/'archival.npz'
LEARNED=ROOT/'learned.npz'
A,C,G,MP,D,L=host.A,host.C,host.G,host.MP,host.D,host.L
BASE=A.wider.MODEL
DT=1/60.
SEED=4491203
N=12
ROLES=('entry','plus','minus')
KEY_SCALE=np.r_[.27,.52,.21,1.18,2.25,2.25,np.full(5,.73),np.full(5,.125),np.full(5,.065)]


def files():
    p=Path('artifacts')
    items=(
        ('tt406_wide_handoff','practice-base','practice-teach'),('tt406_wide_handoff','wide-base','wide-grafted'),
        ('tt410_early_whole_motion','wide-base','wide-taught'),('tt416_achieved_intents','wide-base','wide-learned'),
        ('tt420_autonomous_rate','base','autonomous'),('tt420_autonomous_rate/replication','base','support-first'),
        ('tt422_paired_body_feedback','held-entry','held-feedback'),
        ('tt423_state_history/fresh','assessment-entry','assessment-history'),
        ('tt425_carried_history/confirmation','assessment-entry','assessment-trained'),
        ('tt426_achieved_history','mixed-history','mixed-learned'),('tt426_achieved_history','wider-history','wider-learned'),
        ('tt427_mixed_history','broad-entry','broad-final'),('tt427_mixed_history','narrow-entry','narrow-final'),
        ('tt428_movement_families','mixed-single','mixed-mixture'),('tt428_movement_families','wider-single','wider-mixture'),
        ('tt412_combined_course/stock','held-trained','held-lateral'),
    )
    return [(p/d/(a+'.json.gz'),p/d/(b+'.json.gz')) for d,a,b in items]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(u))!=v for u,v in p['pins'].items()):raise ValueError('Model basis or original assignments changed')
        return p
    sources=files();pool=L.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS);_,_,used,deny,bounds,_=pool.reference.candidate_pool()
    for f in G.manifests(before=449):
        for b in G.fresh.records(_read(f)):
            i=b.get('id',b.get('release'))
            if isinstance(i,int):deny.add(i)
            used.update(b[k] for k in ('seed','reply_seed') if isinstance(b.get(k),int))
    for f in {q for s in sources for q in s}:
        for c in _read(f)['cards']:
            deny.add(c['id']);used.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    fp=lambda j:digest_json({k:v for k,v in pool.rotate(raw[j]).items() if k!='id'});past={fp(i) for i in deny if i in raw};choices=[]
    for j in sorted(pool.eligible(raw,deny,bounds),key=lambda i:pool.rotate(raw[i])['pos_x']):
        if j%16!=11 or fp(j) in past:continue
        past.add(fp(j));choices.append(j)
    rng=np.random.default_rng(SEED)
    def rs():
        while (k:=int(rng.integers(1,2**30))) in used:continue
        used.add(k);return k
    sets={'development':[],'held':[]}
    for a in np.array_split(choices,4):
        v=list(map(int,rng.choice(a,N//2,replace=False)));sets['development'].extend(v[:N//4]);sets['held'].extend(v[N//4:])
    ROOT.mkdir(exist_ok=True,parents=True);decks={}
    for scope,seq in sets.items():
        rng.shuffle(seq);cards=[dict(pool.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(seq)]
        d=dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in seq},cap=G.CAP);decks[scope]=d
        folder=ROOT/scope;folder.mkdir(exist_ok=True);_write(folder/'active-plan.json',d)
    names=(*{q for s in sources for q in s},Path(__file__),Path(L.__file__),G.FEEDS,G.COURSE.OPTIC,L.SOURCE,G.weights(L.SOURCE),BASE,
           *(ROOT/s/'active-plan.json' for s in decks))
    p=dict(schema='tt449-continuous-signed-advantage-acquisition', seed=SEED, source=[[str(a),str(b)] for a,b in sources],
       pins={str(f):_hash(f) for f in names},decks=decks,held_condition='Always play all held points as a separate frozen comparison after physically completed development.',
       training='Historical tapes include return wins, return losses, both-paid and both-failed. At the same exact native incoming and aligned '
           'public optical and actual encoder/ref clocks, associate signed issued-rate differences with paid and powered outcome differences. '
           'These policy-generated differences are physically factual, not isolated single-clock causal gradients. An unfiltered paired full '
           'TT381 development docket separately enacts mirrored continuous corrections around the same base, with continuous discovery noise '
           'sampled in covariance learned from actual archive rate differences. No axis menu, learned trajectory selector, depth-latched '
           'stroke, table sector switch, or near planner. Both signs, actual ordinary reference, every failure and every no-feed remain scored.',
       deployment='Fit a local ridge slope of signed payoff against signed rate changes using old and actual new measured contrasts. '
           'Estimate base competence from all admitted archived unfiltered grade contexts, not just old terminal faults. Regularize toward '
           'the original action when action support, prior paired consistency or expected signed benefit is weak. One signed joint command '
           'per current camera/encoder observation. No playback, reward at runtime, planned arm motion, hidden upcoming ball or far flag.',
       assessment='Twelve all-assigned genuinely new complete points on full mixed TT381 for development and twelve wholly different '
           'same-law held starts with the frozen original and acquired feedback. Same exact public playing sensors and body. Verify actual '
           'timed noncentral crossings and real paid/answered gains separately from later divergence. No tuning on held.')
    _write(PLAN,p);print('TT449 sealed',sets,flush=True);return p


def sensor(row):
    if 'tt386' in row:return row['tt386']['sensor']
    s=row['tt406']['sensor'];return [[v['tick'],v['x'],v['q'],v['ref'],v['phase']] for v in s]


def state(x,q,ref,previous,home):
    return np.r_[np.asarray(x)-[0.,-.93,1.04,0.,-3.8,0.],q[:5]-home[:5],(ref-q)[:5],(q-previous)[:5]]/KEY_SCALE


def collect(row,home):
    z=sensor(row); actions=np.asarray(row['actions']);views={};last=np.asarray(z[0][2]);offers=row['placements']['delivered'];by={o['leg']:o for o in offers};x0=[];keys={}
    if len(z)!=len(actions):raise ValueError('Actual camera and signed actuation sequence differ')
    for v,cmd in zip(z,actions,strict=True):
        j,x,q,ref=v[:4];q,ref=np.asarray(q),np.asarray(ref)
        if x is not None and x[4]<-.9:keys[int(j)]=(state(x,q,ref,last,home),q[:5],cmd[:5],np.asarray(x),last[:5]-q[:5])
        last=q
    for o in offers:
        leg=o['leg'];hit=o['near_contact'];start=max(0,int(np.ceil(o['far_contact']['time']/DT-1e-6)));stop=int(hit['time']/DT+1e-7) if hit else min(start+53,len(z)-1)
        if leg+1 in by:stop=min(stop,int(by[leg+1]['far_contact']['time']/DT)-2)
        seen={k:keys[k] for k in range(start,stop+1) if k in keys}
        score=.45*int(bool(o['near_landed']))+.90*int(bool(o['near_landed'] and leg+1 in by))
        if not seen:continue
        fp=arrival(row['events'],o);want=(leg,fp);views[want]=dict(score=score,rows=seen,leg=leg)
        for k in sorted(seen)[::3]:x0.append((seen[k][0],float(bool(o['near_landed'] and leg+1 in by))))
    return views,x0


def measures(a,b):
    home=np.asarray(a['ready']);out=[];nom=[];ledger=[];right={(r['shot']['id'],r['opponent_seed']):r for r in b['rows']}
    for z in a['rows']:
        i=z['shot']['id'];h=right.get((i,z['opponent_seed']))
        if h is None:continue
        p,n=collect(z,home);q,_=collect(h,home);nom.extend((x,y,i) for x,y in n)
        for k in sorted(p.keys()&q.keys()):
            left,right0=p[k],q[k];u,v=left['rows'],right0['rows'];diff=q[k]['score']-p[k]['score'];eligible=[]
            for j in sorted(u.keys()&v.keys()):
                e,f=u[j],v[j];x,qa,a0,xa,va=e;y,qb,b0,xb,vb=f
                w=np.linalg.norm((xa-xb)/KEY_SCALE[:6]);head=np.linalg.norm(qa-qb);rate=np.linalg.norm(va-vb)
                d=b0-a0
                if w>.43 or head>.22 or rate>.10 or np.linalg.norm(d)<.075:continue
                eligible.append((.5*(x+y),d,diff,i,(.5*(a0+b0)),np.exp(-.5*(head/.14)**2-.3*(rate/.08)**2)))
            if not eligible:continue
            # Every receipt has comparable weight regardless of its dwell time; no synthetic clock rewards.
            n0=len(eligible[::2]);out.extend((x,d,dy,j,u,w/n0**.75) for x,d,dy,j,u,w in eligible[::2])
            ledger.append(dict(id=i,leg=k[0],incoming=k[1],delta=float(diff),matched_action_rows=n0))
    return out,nom,ledger


def save(path,all_rows,comp):
    x,dx,y,g,u,w=map(np.asarray,zip(*all_rows,strict=True));sx,sy,sg=map(np.asarray,zip(*comp,strict=True))
    data=np.cov(dx.T,aweights=w)+.018*np.eye(5);ev,eig=np.linalg.eigh(data);sample=eig@np.diag(np.sqrt(ev/ev.max()))
    np.savez_compressed(path,key=x,du=dx,y=y,groups=g,command=u,weight=w,nominal_x=sx,nominal_y=sy,nominal_groups=sg,exploration=sample)


def load(path):
    with np.load(path) as d:return {k:d[k] for k in d.files}


def archive(p):
    if ARCHIVE.exists():
        v=_read(ROOT/'archival-evidence.json')
        if v['protocol']!=_hash(PLAN) or v['model']!=_hash(ARCHIVE):raise ValueError('Corrupt archival basis')
        return v
    gathered=[];neg=[];by=[]
    for name1,name2 in p['source']:
        a,b=(_read(Path(f)) for f in (name1,name2));x,n,z=measures(a,b);gathered.extend(x);neg.extend(n)
        by.append(dict(source=[name1,name2],matched=z,points=len(a['rows'])+len(b['rows']),actual_rows=len(x),nominal_rows=len(n)))
    if len({r[3] for r in gathered if r[2]})<18:raise ValueError('No adequate matched successes and failures to teach a broad motor direction')
    save(ARCHIVE,gathered,neg)
    v=dict(protocol=_hash(PLAN),model=_hash(ARCHIVE),actual_rows=len(gathered),nominal_rows=len(neg), sources=by,
           matched_receipt_delta=dict(Counter(str(q['delta']) for a in by for q in a['matched'])),
           independent_nonzero_sources=len({r[3] for r in gathered if r[2]}))
    _write(ROOT/'archival-evidence.json',v);print('TT449 archived evidence',v['actual_rows'],v['independent_nonzero_sources'],v['matched_receipt_delta'],flush=True);return v


class Field:
    def __init__(self,data):
        self.d=data;self.a=cKDTree(data['key']);self.n=cKDTree(data['nominal_x'])
    @staticmethod
    def w(d,g):
        _,j,n=np.unique(g,return_inverse=True,return_counts=True)
        return np.exp(-.5*(d/.92)**2)*np.clip((2.10-d)/.80,0.,1.)/np.sqrt(n[j])
    def direction(self,x,u):
        m=self.d;d,i=self.a.query(x,k=min(len(m['y']),78));nd,ni=self.n.query(x,k=min(len(m['nominal_y']),52))
        w=self.w(d,m['groups'][i])*m['weight'][i] * np.exp(-.22*np.sum((m['command'][i]-u)**2,1));mass=w.sum()
        nw=self.w(nd,m['nominal_groups'][ni]);risk=(.65+nw@m['nominal_y'][ni])/(1.40+nw.sum())
        if mass<.08:return np.zeros(5),0.,float(risk)
        Z=m['du'][i];Y=m['y'][i];W=w/(.30+mass);vec=np.linalg.solve(Z.T@(W[:,None]*Z)+.14*np.eye(5),Z.T@(W*Y));a=float(np.linalg.norm(vec))
        if a<1e-7:return np.zeros(5),0.,float(risk)
        # Require agreeing signed evidence from more than one release, shrink action with high baseline efficacy.
        inferred=Z@vec;agree=float((W@(Y*inferred))/(.06+W@np.abs(Y*inferred)));groups=len(set(m['groups'][i][(np.abs(Y)>.15)&(w>.008)]))
        gain=np.clip((mass-.05)/.82,0.,1.)*min(1.,max(0.,(groups-1)/2.)) * np.clip(agree,0.,1.) * (1.-.59*risk)
        return vec/min(.68,max(.21,a))*gain,float(gain),float(risk)


class Reader(A.lesson.Carried):
    def __init__(self,path,role,legacy=0):
        self.field=Field(load(path));self.role=role;self.point=-1;self.legacy=int(legacy);super().__init__(BASE)
        self.policy_hash=digest_json([self.policy_hash,_hash(path),role])
    def begin(self):
        super().begin();self.point+=1;self.qprev=None;self.drift=np.zeros(5);self.random=None;self.scan=np.random.default_rng(SEED+441 if self.point<self.legacy else [SEED+441,self.point]);self.episode_clock=0
    def command(self,x,q,ref,stride,lo,hi):
        val,k,s=super().command(x,q,ref,stride,lo,hi);q0=q if self.qprev is None else self.qprev;self.qprev=q.copy();self.episode_clock+=1
        if self.role=='entry':return val,k,s
        if x is None or x[4]>=-.9:
            if x is not None and x[4]>.8:self.random=None
            self.drift*=.62;return val,k,s
        feature=state(x,q,ref,q0,self.home);z,support,risk=self.field.direction(feature,val[:5]);r=np.zeros(5)
        if self.role in ('plus','minus'):
            # The same seed and causal receive-state policy generate opposite real discovery bias.
            if self.random is None:
                e=self.field.d['exploration']@self.scan.normal(size=5);self.random=e/max(np.linalg.norm(e),1e-6)
            r=(1 if self.role=='plus' else -1)*(.29*z+.21*(1.-.42*risk)*self.random)
        else:r=.43*z
        self.drift=.55*self.drift+.45*r;v=val.copy();v[:5]+=np.clip(self.drift,-.38,.38)
        v=np.clip((np.clip(ref+np.clip(v,-.8,.8)*stride,lo,hi)-ref)/stride,-.8,.8)
        self.calls['physical_metric_choice']+=1;self.calls['material_signed_change']+=int(max(abs(v-val))>.025)
        self.calls['strong_support']+=int(support>.06)
        return v,feature,s


@contextmanager
def bind(p,scope):
    d=p['decks'][scope];root=ROOT/scope
    if _read(root/'active-plan.json')!=d:raise ValueError('Changed true held measured shots')
    with patch.object(L,'ROOT',root),patch.object(L,'N',N),patch.object(L,'seal',lambda:dict(full_active=d)):yield


def play(p,scope,role,path):
    f=ROOT/scope/(role+'.json.gz');r=Reader(path,role,p.get('legacy_development_points',0));completed=0
    if f.exists():
        old=_read(f);completed=len(old['rows'])
        if old['cards']!=p['decks'][scope]['assessment'] or any(x['tt386']['policy_sha256']!=r.policy_hash for x in old['rows']):raise ValueError('Changed direct controller on resume')
        if len(old['rows'])==N:return L.h.finished(f,N)
    r.point=completed-1
    with (bind(p,scope),patch.object(MP,'play',D.play(r)), patch.object(MP,'DeepField',lambda *a,**kw:None),
          patch.object(G,'ContinuePlayer',D.Checkpoint)):
        D.benchmark.play(L.SOURCE,f,'mixed')
    return L.h.finished(f,N)


def update(p):
    h=load(ARCHIVE);x=np.asarray(h['key']);out=[(x[i],h['du'][i],h['y'][i],h['groups'][i],h['command'][i],h['weight'][i]) for i in range(len(x))]
    o=[(x,y,i) for x,y,i in zip(h['nominal_x'],h['nominal_y'],h['nominal_groups'],strict=True)]
    receipt=[];f={k:ROOT/'development'/(k+'.json.gz') for k in ROLES};games={k:L.h.finished(p,N) for k,p in f.items()}
    for roles in (('entry','plus'),('entry','minus'),('minus','plus')):
        u,v,why=measures(*(games[q] for q in roles));out.extend((x,d,dy,j,c,2.3*w) for x,d,dy,j,c,w in u)
        if roles[0]=='entry':o.extend(v)
        receipt.append(dict(roles=roles,compared=why,actual_new_windows=len(u)))
    if LEARNED.exists():
        d=_read(ROOT/'learning.json')
        if d['resulting_model']!=_hash(LEARNED) or d['actual_rows']!=len(out)-len(x) or any(_hash(f[k])!=h for k,h in d['development_tapes'].items()):raise ValueError('Current learned response differs from saved real evidence')
        return d
    save(LEARNED,out,o)
    d=dict(protocol=_hash(PLAN),development_tapes={k:_hash(e) for k,e in f.items()},actual_rows=len(out)-len(x),
           resulting_model=_hash(LEARNED),physically_attained_sources=receipt)
    _write(ROOT/'learning.json',d);print('TT449 acquired',d['actual_rows'],'new actuated rows',flush=True);return d


def report(p):
    result={}
    for scope in p['decks']:
        roles=ROLES if scope=='development' else ('entry','learned');records={};arr={};full={}
        for role in roles:
            f=ROOT/scope/(role+'.json.gz');s=L.h.finished(f,N);score=[];C0=Counter();success=[];caps=Counter();abandon=[];act=Counter();arr[role]=[]
            if s['cards']!=p['decks'][scope]['assessment']:raise ValueError('Dropped held assignment')
            for r in s['rows']:
                a=r['tt386'];
                if r['searches'] or r['planner'] or a['candidate_rollouts'] or a['runtime_training_only_observer']:raise ValueError('Not one continuous direct feedback arm')
                f0=official.tally(r,'wide');arr[role].append(f0.pop('exact_inputs'));C0.update(f0['counts']);caps[terminals.terminal(r,f0)]+=1
                score.append(f0['return_count']);act.update(a['readouts'])
                for z in f0['tape_receipts']:
                    if z.get('receive_line') is None:continue
                    x,y,h=z['receive_line']['xyz'];category='left' if x<-.23 else 'right' if x>.23 else 'central';j=success.append(dict(id=r['shot']['id'],leg=z['leg'],x=x,z=h,grade=z['grade'],powered=z['powered_answer'],noncentral=bool(abs(x)>.23 or h<.925 or h>1.12),category=category))
                abandon.append(dict(id=r['shot']['id'],physical=f0))
            z=np.asarray(score)[:,0];n=[s for s in success if s['noncentral']]
            records[role]=dict(total=np.sum(score,0).tolist(),scores=score,median=float(np.median(z)),zeros=int(sum(z==0)),ge5=int(sum(z>=5)),ge10=int(sum(z>=10)),maximum=int(max(z)),
                 receipts=dict(C0),terminal=dict(caps),physical=abandon,actuated=dict(act),noncentral_deliveries=len(n),noncentral_paid=sum(s['grade']=='paid' for s in n),
                 noncentral_powered=sum(s['powered'] for s in n),actual_lines=success,tape=_hash(f))
        comp={}
        for role in roles[1:]:
            ex=[]
            for c,a,b in zip(p['decks'][scope]['assessment'],arr['entry'],arr[role],strict=True):
                for z in sorted(a.keys()&b.keys()):
                    u,v=a[z],b[z];ex.append(dict(id=c['id'],leg=z[0],arrival=z[1],old=u['grade'],new=v['grade'],
                        answered=[u['powered_answer'],v['powered_answer']],line=u['receive_line']))
            delta=np.asarray(records[role]['scores'])[:,0]-np.asarray(records['entry']['scores'])[:,0];rng=np.random.default_rng(SEED+1)
            comp[role]=dict(exact=ex,better=int(sum(delta>0)),worse=int(sum(delta<0)),tie=int(sum(delta==0)),mean=float(np.mean(delta)),
                bootstrap95=np.quantile(rng.choice(delta,size=(10000,N),replace=True).mean(1),[.025,.975]).tolist())
        result[scope]=dict(roles=records,comparison=comp);print('TT449 actual',scope,{k:(v['total'],v['median'],v['ge5'],v['noncentral_paid'],v['noncentral_deliveries']) for k,v in records.items()},flush=True)
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),archive=_hash(ARCHIVE),learning=_hash(LEARNED),results=result))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','archive','development','held','report','all'));s=p.parse_args();p=seal()
    if s.stage in ('archive','all'):archive(p)
    if s.stage in ('development','all'):
        for r in ROLES:play(p,'development',r,ARCHIVE)
        update(p)
    if s.stage in ('held','all'):
        for r in ('entry','learned'):play(p,'held',r,LEARNED)
    if s.stage in ('report','all'):report(p)

"""Late direct footprint and exit feedback identified by real short signed joint probes."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context,Value
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt445_optical_footprint as foot, tt416_optical_departure as outward
from . import tt433_local_seed_learning as local, tt441_independent_receives as data
from . import tt440_shared_prefix as shared
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt446_late_footprint')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'model.json.gz';BRANCH=ROOT/'matched-branches.json.gz'
T=foot.game;C,G,MP=T.C,T.G,T.MP
SEED=4461203
SOURCE=Path('artifacts/tt441_independent_receives/held-empty.json.gz')
EARLY_SOURCES=tuple(foot.SOURCES)
AXES=np.array([0,2,3])
DEPTH=(-1.125,-1.285)
MAX=16
END=140
PAIRED_CANDIDATES=5
W0=foot.base.SEED_MAP
WORLD=None
TRACES=None


def plain_referee(events):
    # Only official public legal-return times, score sides, and point ending.
    far=[v['time']/MP.DT for v in events if v['kind']=='legal_return' and v['side']==-1]
    near=[v['time']/MP.DT for v in events if v['kind']=='legal_return' and v['side']==1][1:]
    ends=[v['time']/MP.DT for v in events if v['kind']=='point']
    return far,near,ends


def optical_out(s,begin):
    pts=[(v[0],None if v[1] is None else v[1][:3]) for v in s if v[0]%2==0]
    d=outward.describe(pts,begin)
    far=d['crossings'][1];clock=d['clock']
    return [None if far is None else float(far[2]),
            None if far is None or clock is None or far[0]<=clock else float((far[0]-clock)*MP.DT),
            d['observed_forward_m']]


def public_cases(s,events,ident):
    f,N,ends=plain_referee(events);frames={v[0]:v for v in s};rows=[]
    for j,t in enumerate(f):
        end=f[j+1] if j+1<len(f) else ends[-1] if ends else s[-1][0]+1
        paid=any(t<=x<end for x in N);answered=paid and j+1<len(f)
        interval=[v for v in s if t-.5<=v[0]<min(end,t+34) and v[1] is not None and v[1][4]<-.90]
        for i,depth in enumerate(DEPTH):
            b=next((v for v in interval if -1.565<v[1][1]<depth),None)
            if b is None:continue
            tick,x,q,r,*_=b
            if end<tick+2:continue
            off=foot.footprint(s,tick,end)
            past=frames[tick-1][2] if tick-1 in frames else q
            rows.append(dict(id=ident,leg=j,phase=i,tick=tick,paid=paid,answered=answered,
                             key=foot.cue_key(x,q,r,past).tolist(),offset=None if off is None else np.asarray(off).tolist(),
                             exit=optical_out([v for v in s if tick<=v[0]<end],tick),
                             x=x,q=q,reference=r))
    return rows


def enrolled():
    a=_read(SOURCE)['rows']; options=[]
    for r in a:
        f=public_cases(r['controls'],r['events'],r['id']); g={}
        for q in f:g.setdefault(q['leg'],{})[q['phase']]=q
        for leg,qs in g.items():
            x=qs.get(0);y=qs.get(1)
            if x is None or y is None or x['offset'] is None or y['offset'] is None:continue
            if y['tick']-x['tick']<2:continue
            if x['paid'] and not x['answered']:continue
            options.append(dict(id=r['id'],leg=leg,prior_paid=x['paid'],prior_answer=x['answered'],
                                phases=[x,y]))
    rng=np.random.default_rng(SEED);settled=[];used=set()
    for paid in (False,True):
        rr=[q for q in options if q['prior_paid']==paid];codes=rng.permutation(len(rr))
        lane=[]
        # At least two distinct later physical body states if available in each category.
        for later,quota in ((True,2),(False,PAIRED_CANDIDATES-2)):
            sel=[]
            for k in codes:
                q=rr[int(k)]
                if q['id'] in used or bool(q['leg'])!=later:continue
                used.add(q['id']);sel.append(q)
                if len(sel)==quota:break
            lane+=sel
        for k in codes:
            if len(lane)>=PAIRED_CANDIDATES:break
            q=rr[int(k)]
            if q['id'] not in used:used.add(q['id']);lane.append(q)
        if len(lane)<4:raise ValueError('Insufficient public late observations in one outcome group')
        settled+=lane
    for i,row in enumerate(settled):row['axes']=[[int((i+p+j)%3) for j in (0,1)] for p in (0,1)]
    return settled


def reserve():
    ref=C.mixed.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for f in G.manifests(before=446):
        for q in G.fresh.records(_read(f)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    def fp(j):return digest_json({k:v for k,v in ref.rotate(raw[j]).items() if k!='id'})
    hist={fp(j) for j in deny if j in raw};ids=[]
    for j in sorted(ref.eligible(raw,deny,bounds)):
        if j%16!=10 or fp(j) in hist:continue
        hist.add(fp(j));ids.append(j)
    rng=np.random.default_rng(SEED+1)
    def rs():
        while (j:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(j);return j
    a=[dict(ref.card(j,'full',i,rs()),opening='random',profile='reach',reply_seed=rs())
       for i,j in enumerate(rng.permutation(ids).tolist()[:120])]
    a.sort(key=lambda q:C.central_draw(q,0)[0]);b=[]
    for z in np.array_split(np.arange(len(a)),4):b+=[a[int(j)] for j in rng.choice(z,MAX//4,replace=False)]
    rng.shuffle(b);b=[dict(z,index=i) for i,z in enumerate(b)]
    return dict(assessment=b,shots={str(q['id']):ref.rotate(raw[q['id']]) for q in b},cap=G.CAP)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in p['pins'].items()):raise ValueError('Changed sealed physical TT446 treatment or source')
        return p
    b=enrolled();a=reserve()
    p=dict(schema='tt446-reobserved-late-footprint-and-outward-effects',training=b,held=a,
           depth_phase=list(DEPTH),axis_order=AXES.tolist(),
           design='Use actual late public stereo and encoder state at -1.125 m and refresh at -1.285 m. Learn opposite signed '
                  'actual current direct motor increments on actual independently measured G5 successes and misses. Two independently '
                  'assigned axes of yaw, elbow, wrist flex per phase per release. Use closed-loop bounded corrections only while '
                  'public observations are inward and near enough. Footprint and outgoing optical quality both learn their own '
                  'masked action responses, including distinct legal and powered comparisons. No native contact/pose labels in fit.',
           validation='Scale and freeze one controller. Compare with original G5 on all 16 wholly new native complete central '
                      'points if actual late body motion and a usable physical effect fit materialize. Keep both legal/powered, '
                      'all failed far targets, no ready resets and actual impact on later unassisted continuations.',
           pins={str(f):_hash(f) for f in (Path(__file__),Path(foot.__file__),Path(shared.__file__),*EARLY_SOURCES,
                     SOURCE,data.PLAN,W0,foot.board.MAP,G.COURSE.OPTIC,G.FEEDS,C.core.ATLAS)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);_write(ROOT/'held-plan.json',a)
    print('TT446 sealed',[(r['id'],r['leg'],r['prior_paid'],[v['tick'] for v in r['phases']]) for r in b],
          'fresh',[c['id'] for c in a['assessment']],flush=True)
    return p


def available(q,ref,stride,u,lo,hi):
    p=np.maximum(-.60,np.maximum(-.8-u[AXES],(lo[AXES]-ref[AXES])/stride[AXES]-u[AXES]))
    r=np.minimum(.60,np.minimum(.8-u[AXES],(hi[AXES]-ref[AXES])/stride[AXES]-u[AXES]))
    return p,r


class Late(T.old.Feedback):
    def __init__(self,model=None,probe=None,phase=None):
        self.model=model;self.override=probe;self.probe_phase=phase
        super().__init__(np.asarray(_read(W0)['weights']))
    def begin(self):
        super().begin();self.phase=None;self.selected=np.zeros(3);self.usage=[];self.decisions=[];self.last_y=None
    def command(self,x,q,ref,stride,lo,hi):
        known=self.prev_q;u,k,phase=super().command(x,q,ref,stride,lo,hi)
        if x is not None and (x[4]>.30 or x[1]>-.90):
            self.phase=None;self.selected[:]=0.
        if x is None or not (self.latched and x[4]<-.85 and -1.625<x[1]<DEPTH[0]):return u,k,phase
        code=int(x[1]<DEPTH[1]);lower,upper=available(q,ref,stride,u,lo,hi)
        if self.override is not None:
            if code>=self.probe_phase:self.selected=self.override.copy()
        elif self.model is not None and self.phase!=code:
            key=foot.cue_key(x,q,ref,known)
            self.selected,d=self.model.choose(code,key,lower,upper)
            self.decisions.append(dict(tick=self.t,phase=code,amplitude=self.selected.tolist(),**d))
        self.phase=code
        g=float(T.old.smooth((-x[1]-1.10)/.065))*float(T.old.smooth((1.64+x[1])/.08))
        a=np.clip(g*self.selected,lower,upper);v=u.copy();v[AXES]+=a
        if np.any(a):
            self.usage.append(dict(tick=self.t,phase=code,authority=g,increment=a.tolist()))
        return v,k,phase


def init(cores,counter):
    global WORLD,TRACES
    T.world_init(cores,counter);WORLD=T.WORLD;TRACES={r['id']:r for r in _read(SOURCE)['rows']}
    return seal()


def capture(case,r):
    a,res=WORLD[:2];cam,rig,stride,lo,hi=res;c=r['placements']['card']
    nat=_read(data.PLAN)['decks']['held'];shot=nat['shots'][str(c['id'])]
    a.launch(shot,card=c);a.partner.reset(seed=c['seed']);eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    p=Late();f=p.home.copy();s=case['phases'];ends={v['tick']:v['phase'] for v in s};out={}
    for i,z in enumerate(r['controls'][:max(ends)+1]):
        q=a.joints.copy();x=MP.observed(eye,i,cam.capture() if i%2==0 else None,q)
        if not np.array_equal(q,z[2]) or not np.allclose(f,z[3],atol=1e-11,rtol=0.) or (x is None)!=(z[1] is None) or x is not None and not np.allclose(x,z[1],atol=1e-10,rtol=0.):
            raise ValueError('The matched practice state did not repeat actual causal inputs')
        if i in ends:
            packet=dict(past=dict(local.physical_state(p),t=i,q_previous=p.prev_q),q=q,x=x.copy(),ref=f.copy(),t=i,leg=case['leg'],
                        represented_phase=ends[i],g5_state={k:getattr(p,k) for k in ('latched','active','last','blind','when')})
            out[ends[i]]=local.batch.Snapshot(a,eye,rig,packet)
        if i==max(ends):break
        u,_,_=p.command(x,q,f,stride,lo,hi)
        if not np.array_equal(u,z[4]):raise ValueError('Unmodified G5 source signed controls changed')
        v=a.exchange(u,MP.FAR_COMMAND);f=np.clip(f+u*stride,lo,hi)
        if v[2] or v[3]:raise ValueError('Original physics ended before the late cue')
    return out


def branch(snapshot,axis,sign,hash0):
    a,res=WORLD[:2];cam,rig,stride,lo,hi=res;e,s=snapshot.restore(a,rig);ref=s['ref'].copy();j=s['leg'];t0=s['t']
    amplitude=np.zeros(3)
    if axis is not None:amplitude[axis]=sign*([.52,.49,.46][axis])
    p=Late(probe=amplitude,phase=s['represented_phase']);p.restore(s['past'])
    for k,v in s['g5_state'].items():setattr(p,k,v)
    rows=[];e0=len(a.events);end='censored'
    for tick in range(t0,t0+END):
        if tick==t0:q,x=s['q'],s['x']
        else:q=a.joints.copy();x=MP.observed(e,tick,cam.capture() if tick%2==0 else None,q)
        u,_,_=p.command(x,q,ref,stride,lo,hi)
        rows.append([tick,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist()])
        ref=np.clip(ref+u*stride,lo,hi);z=a.exchange(u,MP.FAR_COMMAND)
        events=z[-1]['events']
        if any(v['kind']=='point' for v in events):end='point';break
        if any(v['kind']=='legal_return' and v['side']==-1 for v in events) and len(a.point_placements()['delivered'])>=j+2:
            end='subsequent_power';break
        if z[2] or z[3]:break
    R={b['leg']:b for b in a.point_placements()['delivered']};o=R.get(j)
    h=C.mixed.h.arrival(a.events,o) if o else None
    if h!=hash0:raise ValueError('Changed original actual incoming physical receipt')
    xs=foot.footprint(rows,t0,t0+42)
    signed=np.zeros(3)
    for z in p.usage:
        signed+=np.asarray(z['increment'])
    signed/=max(1e-4,sum(r['authority'] for r in p.usage))
    return dict(axis=axis,sign=sign,paid=bool(o['near_landed']),answered=bool(o['near_landed'] and j+1 in R),stop=end,
                footprint=None if xs is None else xs.tolist(),exit=optical_out(rows,t0),
                controls=rows,issued=p.usage,empirical_action=signed.tolist(),receipt_sha256=h,
                official=[v for v in a.events[e0:] if v['kind'] in ('point','legal_return')],native_audit=a.events[e0:])


def measure(c):
    book=TRACES[c['id']];j=c['leg'];P={r['leg']:r for r in book['placements']['delivered']}
    h=C.mixed.h.arrival(book['events'],P[j])
    begin=process_time();sn=capture(c,book);out=[]
    for code in range(2):
        base=branch(sn[code],None,0,h)
        if base['paid']!=c['prior_paid'] or base['answered']!=c['prior_answer']:
            raise ValueError('Original late signed zero did not reproduce the actual native outcome')
        if [s[4] for s in base['controls']]!=[s[4] for s in book['controls'][c['phases'][code]['tick']:c['phases'][code]['tick']+len(base['controls'])]]:
            raise ValueError('Zero late correction diverged from original signed controls')
        alts=[]
        for axis in c['axes'][code]:
            alts.append([branch(sn[code],axis,sign,h) for sign in (1,-1)])
        out.append(dict(phase=code,control=base,pairs=alts))
    return dict(id=c['id'],leg=j,phases=out,cpu_s=process_time()-begin)


def acquire(cores):
    p=seal();h=_hash(PLAN);out=_read(BRANCH) if BRANCH.exists() else dict(protocol=h,rows=[])
    if out['protocol']!=h:raise ValueError('No new assignments upon physical resume')
    done={r['id']:r for r in out['rows']};keys=p['training'];ctx=get_context('spawn')
    with ctx.Pool(len(cores),initializer=init,initargs=(tuple(cores),ctx.Value('i',0))) as Q:
        for a in Q.imap_unordered(measure,[r for r in keys if r['id'] not in done],chunksize=1):
            done[a['id']]=a;out['rows']=[done[r['id']] for r in keys if r['id'] in done]
            _write(BRANCH,out)
            print('TT446 native paired',a['id'],a['leg'],[[[q['paid'],q['answered'],q['stop']] for q in r]
                  for ph in a['phases'] for r in ph['pairs']],flush=True)
    return out


def difference(a,b):
    def Y(d):
        g=[None,None] if d['footprint'] is None else d['footprint']
        return np.asarray([*g,*d['exit'],float(d['paid']),float(d['answered'])],dtype=float)
    z=.5*(Y(a)-Y(b))
    if a['stop']=='censored' or b['stop']=='censored':z[-2:]=np.nan
    return [float(x) if np.isfinite(x) else None for x in z]


def nominal():
    rows=[]
    for f in EARLY_SOURCES:
        for r in _read(f)['rows']:rows.extend(public_cases(r['public'],r['events'],r['id']))
    for r in _read(SOURCE)['rows']:rows.extend(public_cases(r['controls'],r['events'],r['id']))
    for r in _read(data.ACQ)['rows']:
        x=r['baseline'];rows.extend(public_cases(x['controls'],x['events'],x['id']))
    return rows


def fit():
    p=seal();d=_read(BRANCH)
    if d['protocol']!=_hash(PLAN) or [x['id'] for x in d['rows']]!=[x['id'] for x in p['training']]:
        raise ValueError('Keep every actual matched acquired case')
    n=nominal();c=[];yes=Counter()
    for z,r in zip(p['training'],d['rows'],strict=True):
        for ph in r['phases']:
            x=z['phases'][ph['phase']]
            for a,b in ph['pairs']:
                du=.5*(np.asarray(a['empirical_action'])-b['empirical_action'])
                y=difference(a,b)
                what=dict(cue=x['key'],id=r['id'],phase=ph['phase'],actual_signed_delta=du.tolist(),observed_effect=y)
                c.append(what)
                yes.update(dict(pairs=1,material_effect=np.linalg.norm(du)>.09,
                                footprint_pair=y[0] is not None,visible_exit_height_pair=y[2] is not None,
                                power_flip=bool(y[-1]),legal_flip=bool(y[-2])))
    phys=bool(yes['material_effect']>=8 and yes['footprint_pair']>=10 and yes['visible_exit_height_pair']>=10)
    x=dict(protocol=_hash(PLAN),effect_tape=_hash(BRANCH),nominal=n,differences=c,counts=dict(yes),
           held_open=phys,root_aim='G5 unchanged; target empirical paid geometry and measurable good outgoing quality')
    _write(MODEL,x);print('TT446 fit',dict(yes),'open',phys,flush=True);return x


OUTPUT_SCALE=np.array([.037,.037,.21,.10,.55])
WEIGHT=np.array([1.0,1.0,.76,.24,.35])


class Phase:
    def __init__(self,n,p):
        self.raw=np.asarray([x['key'] for x in n]);self.center=self.raw.mean(0);self.scale=np.maximum(self.raw.std(0),.035)
        self.x=(self.raw-self.center)/self.scale
        self.y=np.asarray([[(np.nan if u is None else u) for u in [*(r['offset'] or [None,None]),*r['exit']]] for r in n])
        self.good=np.asarray([.62*r['paid']+.38*r['answered'] for r in n])
        self.t=(np.asarray([q['cue'] for q in p])-self.center)/self.scale
        self.a=np.asarray([q['actual_signed_delta'] for q in p])
        self.d=np.asarray([q['observed_effect'] for q in p],dtype=float)
        self.g=np.asarray([q['id'] for q in p])

    def infer(self,key,lo,hi):
        t=(key-self.center)/self.scale
        w=np.exp(-.68*np.mean((self.x-t)**2,axis=1));v=np.c_[np.ones(len(w)),self.x-t];n=len(t)+1
        reg=np.eye(n)*1.9;reg[0,0]=.008
        guess=np.full(5,np.nan);target=np.full(5,np.nan);TOL=np.full(5,np.inf)
        for j in range(5):
            mask=np.isfinite(self.y[:,j]);xx=v[mask];ww=w[mask];y=self.y[mask,j]
            if len(y)<5 or np.sum(ww*self.good[mask])<.20:continue
            guess[j]=np.linalg.solve(xx.T@(ww[:,None]*xx)+reg,xx.T@(ww*y))[0]
            f=ww*self.good[mask];target[j]=np.average(y,weights=f)
            TOL[j]=max(.15*OUTPUT_SCALE[j],.63*np.average(abs(y-target[j]),weights=f))
        x=np.nan_to_num((target-guess)/OUTPUT_SCALE); ok=np.isfinite(guess)&np.isfinite(target)
        ss=np.divide(TOL,OUTPUT_SCALE);error=np.sign(x)*np.maximum(abs(x)-ss,0.)
        error[2]=max(0.,error[2]);error[3]=min(0.,error[3]);error[4]=max(0.,error[4])
        f=np.exp(-.62*np.mean((self.t-t)**2,axis=1))
        for i in set(self.g):
            k=self.g==i;f[k]/=max(1.,f[k].sum()/1.4)
        binding=np.zeros((7,3))
        for j in range(7):
            mask=np.isfinite(self.d[:,j]);A=self.a[mask];q=f[mask];y=self.d[mask,j]
            if np.sum(q)<.18:continue
            binding[j]=np.linalg.solve(A.T@(q[:,None]*A)+.065*np.eye(3),A.T@(q*y))
        effect=binding[:5]/OUTPUT_SCALE[:,None]
        use=np.asarray(WEIGHT)*ok
        score=binding[5]+.78*binding[6]
        K=effect.T@(use[:,None]*effect)+.34*np.eye(3)
        bb=effect.T@(use*error)+.12*score*min(1.,np.linalg.norm(error)/.7)
        a=np.clip(np.linalg.solve(K,bb),lo,hi)
        eta=1./max(.001,np.linalg.norm(K,ord='fro'))
        for _ in range(2):a=np.clip(a+eta*(bb-K@a),lo,hi)
        predicted=float(np.linalg.norm(use*error)**2-np.linalg.norm(use*(error-effect@a))**2)
        if f.sum()<.54 or predicted<.025 or score@a<-.045:a[:]=0.
        info=dict(predicted_gain=predicted,support=float(f.sum()),official_effect=float(score@a),
                  predicted_foot=[float(r) if np.isfinite(r) else None for r in guess],
                  target=[float(r) if np.isfinite(r) else None for r in target])
        return a,info


class Learned:
    def __init__(self,m):
        self.readers=[Phase([r for r in m['nominal'] if r['phase']==i],[r for r in m['differences'] if r['phase']==i]) for i in range(2)]

    def choose(self,phase,key,lo,hi):
        return self.readers[phase].infer(key,lo,hi)


def receipt(a,actions):
    p=a.point_placements();s=MP.audit(a.events,opening_side=1)
    if a.events[-1]['kind']!='point':raise ValueError('A complete normal physical point must finish naturally')
    return dict(own=s['learner'],far=s['opponent'],placements=p,events=a.events.copy(),actions=actions,
                seconds=a.data.time)


def play(core):
    p=seal();f=ROOT/'held-physical.json.gz';m=_read(MODEL)
    if not m['held_open']:return None
    d=p['held'];asgn=d['assessment'];doc=_read(f) if f.exists() else dict(protocol=_hash(PLAN),model=_hash(MODEL),rows=[])
    if doc['protocol']!=_hash(PLAN) or doc['model']!=_hash(MODEL) or [x['id'] for x in doc['rows']]!=[x['id'] for x in asgn[:len(doc['rows'])]]:
        raise ValueError('Different frozen assessment after resumption')
    T.world_init([core],Value('i',0));model=Learned(m)
    for c in asgn[len(doc['rows']):]:
        a,b=Late(),Late(model);start=process_time()
        with patch.object(shared,'receipt',receipt):
            rows,common=shared.play_pair(T.WORLD,c,d['shots'][str(c['id'])],a,b)
        doc['rows'].append(dict(id=c['id'],base=rows[0],learned=rows[1],common_ticks=common,
                             decisions=b.decisions,actual_corrections=b.usage,physical_cpu_s=process_time()-start))
        _write(f,doc)
        print('TT446 fresh native',c['index']+1,c['id'],rows[0]['own'],rows[1]['own'],len(b.usage),flush=True)
    return doc


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('step',choices=('seal','acquire','fit','play'));a.add_argument('--cores',type=int,nargs='+',default=[4,1])
    s=a.parse_args()
    if s.step=='seal':seal()
    elif s.step=='acquire':acquire(s.cores)
    elif s.step=='fit':fit()
    else:play(s.cores[0])

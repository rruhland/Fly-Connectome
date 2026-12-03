"""Generate continuous corrections in a learned model, then acquire from real play."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt409_lateral_course as broad
from . import tt435_effect_report as paired
from . import tt448_checkpoint_continuation as continued
from . import tt452_short_model as dyna
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

T=dyna.previous; C,G,MP=T.C,T.G,T.MP
ROOT=dyna.ROOT;PLAN=ROOT/'protocol.json'; FIELD=ROOT/'distilled.npz'; OUT=ROOT/'distill.json'; ACTUAL=ROOT/'earned.json'
SEED=4528761
BASE=T.b.old.course.old.Feedback
PT={'practice':12,'held':16}
SCALE=np.array([.22,.30,.22,1.0,1.05,2.6,.45,.26,.40,.50,.42,.13,.13,.13,.13,.13,.070,.070,.070,.070,.070])
A=np.array([.65,.53,.62,.59,.56]);RANGE=(-1.43,-.73)
MOTION=None
VALUE=None
SAMPLES=None
WORLD=None
ENTRY=None


def draw(c,leg):return TIGHT(c,leg) if c.get('exposure')=='compact' else broad.draw('lateral',c,leg)
TIGHT=T.b.draw


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed registered model, prior or measured source')
        return p
    f=_read(dyna.METRICS)
    if not all(f['advancement'].values()):raise ValueError('Held factual and signed authority gate did not clear')
    pool=C.mixed.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,limits,_=pool.reference.candidate_pool();manifests=set(G.manifests(before=452))
    for x in Path('artifacts').glob('tt4[3-5][0-9]_*'):
        if x==ROOT:continue
        manifests.update(x.glob('*plan.json'));manifests.update(x.glob('**/protocol.json'))
    for x in manifests:
        for z in G.fresh.records(_read(x)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    def checksum(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    existing={checksum(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        q=checksum(i)
        if i%16==2 and q not in existing:ids.append(i);existing.add(q)
    rng=np.random.default_rng(SEED);rng.shuffle(ids);decks={}
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(n);return n
    for scope,n in PT.items():
        cards=[]
        for mode in ('compact','lateral'):
            x=ids[:50];del ids[:50]
            pool0=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed(),exposure=mode) for j,i in enumerate(x)]
            pool0.sort(key=lambda c:draw(c,0)[0]);n0=n//2
            # Equal left and right requests, with both inside and outside lateral bands represented.
            ns=list(np.full(4,n0//4));ns[0]+=n0%4//2;ns[-1]+=n0%4-n0%4//2
            for k,s in enumerate(np.array_split(np.arange(len(pool0)),4)):
                cards.extend(pool0[int(j)] for j in rng.choice(s,ns[k],replace=False))
        rng.shuffle(cards); cards=[dict(z,index=i) for i,z in enumerate(cards)]
        decks[scope]=dict(assessment=cards,shots={str(u['id']):pool.rotate(raw[u['id']]) for u in cards})
    p=dict(schema='tt452-short-model-direct-physical-course',decks=decks,
           pins={str(f):_hash(f) for f in (Path(__file__),dyna.MOD,dyna.PLAN,dyna.METRICS,T.PLAN,continued.ENTRY,
                                            T.path('practice','cold'),Path(broad.__file__),T.b.BASE,G.FEEDS,G.COURSE.OPTIC,C.core.ATLAS)},
           method='Separate 8 tick model-generated novel joint rates from physical response. Phase-features in the readout are '
                  'measured stereo depth, current pose/rate, reference error and incoming history. No simulated body or action '
                  'slates run at execution. Protect earned incumbent scores by learning zero on measured previous powered '
                  'examples and on failed physical intervention neighborhoods. Distill from source data only, then physical update.',
           practice='Six compact TT444 and six lateral TT409 genuinely new continuous request points, with physically powered '
                    'original opponent solver and identical player/referee. Both policies play all points natively to completion. '
                    'Shared exact returns are compared through the actual struck flight and preceding signed arm controls. '
                    'The physically proposed action is the continuously varying output of the distorted short-horizon model, not a menu.',
           gate='Open the separate second 8+8 complete-point panel only after two or more genuinely novel exact powered practice '
                'receives on distinct launches, at least one on the lateral law, no net exact powered loss, and no reduction in '
                'whole-point median. Refit only once from actual paired outcomes, then freeze held controls.')
    _write(PLAN,p)
    for k,v in decks.items():_write(ROOT/f'{k}-plan.json',v)
    print('TT452 prospective physical roster',[(k,[(z['id'],z['exposure']) for z in v['assessment']]) for k,v in decks.items()],flush=True)
    return p


def smooth(x):
    q=np.clip(x,0.,1.);return q*q*(3.-2.*q)


def gate(y):
    return smooth((-y-.73)/.075)*smooth((y+1.43)/.16)


def key(x,q,r,v,m):
    return np.concatenate([x-np.array([0.,-1.03,.93,0.,-3.65,0.]),q-m,(r-q),v],axis=-1)/SCALE


def advance(m,q,r,v,last,u,stride,lo,hi):
    u=np.clip(u,np.maximum(-.8,(lo-r)/stride),np.minimum(.8,(hi-r)/stride))
    d=dyna.body_feature(q,r,v,u,last,m.c)@m.b
    return q+d,np.clip(r+u*stride,lo,hi),d,u


def simulate(m,vm,z,k,base,params,rails):
    tick,x,q,r,u,v=z;stride,lo,hi=rails;n=len(params);q0=q[k];r0=r[k];v0=v[k];l0=u[k-1]
    repeats=lambda a:np.repeat(a[None,:],n,axis=0)
    Q,R,V,L=map(repeats,(q0,r0,v0,l0));images={h:m.camera(x[k:k+1],tick[k:k+1],h)[0] for h in dyna.LAGS}
    # Interpolate the already-fitted optical endpoints at intermediate model clocks.
    X=np.stack([x[k],*(images[h] for h in dyna.LAGS)]); kin=[0,*dyna.LAGS]
    optical=np.column_stack([np.interp(np.arange(9),kin,X[:,j]) for j in range(6)])
    inputs=[];rates=[];body=[];out=[];c0=0
    for i,nom in enumerate(base):
        b=i/7.;g=float(gate(optical[i,1])); correction=(params[:,0]*(1.-b)+params[:,1]*b)*g
        inputs.append(key(repeats(optical[i]),Q,R,V,m.c));U=nom+correction
        Q,R,V,L=advance(m,Q,R,V,L,U,stride,lo,hi)
        rates.append(L-nom);body.append(dyna.board().predict(Q)[:,:3]);
        if i+1 in (5,8):
            xnext=repeats(optical[i+1]);p,dist=vm.score(dyna.task(xnext,Q,V));
            out.append((p[:,0]*.27+p[:,1]*.73,dist));
    motion=np.asarray(rates); effort=np.mean(motion**2,axis=(0,2)); support=out[0][1]*.35+out[1][1]*.65
    e=(out[0][0]*.35+out[1][0]*.65)-.075*np.maximum(0.,support-.60)-.125*effort
    return e,np.asarray(inputs),motion,np.asarray(body),support


def rails_estimate(full):
    d=[];span=[]
    for i,e,s in full:
        if dyna.split(i)!='train':continue
        z=dyna.pack(s);r,u=z[3:5]; good=abs(u[:-1])>.025
        d.append(np.divide(np.diff(r,axis=0),np.where(good,u[:-1],1.),out=np.full_like(u[:-1],np.nan),where=good));span.append(r)
    d=np.nanmedian(np.concatenate(d),axis=0);span=np.concatenate(span);return d,span.min(0)-.055,span.max(0)+.055


def make_lessons():
    p=seal();start=process_time();rng=np.random.default_rng(SEED+81);m,vm=dyna.load();full,_=dyna.corpus();rails=rails_estimate(full)
    train=[];meta=[];ids=Counter();n_q=0
    for ident,e,s in full:
        if dyna.split(ident)!='train':continue
        z=dyna.pack(s);j,x,q,r,u,v=z
        legit=set(dyna.windows(z,8))
        for leg,kk,grade in dyna.returns(z,e):
            a=next((k for k in range(max(2,kk[0]-5),kk[0]+2) if k in legit and -.98<x[k,1]<-.77),None)
            if a is None:continue
            if ids[(ident,grade[1])]>=3:continue
            ids[(ident,grade[1])]+=1; n_q+=1
            base=u[a:a+8];zero=np.zeros((1,2,5))
            b,st,rate,body,base_support=simulate(m,vm,z,a,base,zero,rails)
            nominal=body[-1,0]
            row=dict(id=ident,leg=leg,late=bool(leg),t=int(j[a]),previous_paid=bool(grade[0]),previous_power=bool(grade[1]),
                     source_body=nominal.tolist(),starting_x=x[a].tolist(),nominal_value=float(b[0]),distilled=False)
            if not grade[1] and base_support[0]<1.65:
                mu=np.zeros((2,5));sg=np.broadcast_to(.46*A,mu.shape).copy();winner=(float(b[0]),zero)
                for step in range(3):
                    samples=np.clip(rng.normal(mu,sg,size=(30,2,5)),-A,A)
                    arr=np.r_[winner[1],samples]; f,*_=simulate(m,vm,z,a,base,arr,rails)
                    elite=np.argsort(f)[-6:];mu=.42*mu+.58*arr[elite].mean(0);sg=np.maximum(.12*A,.52*sg+.48*arr[elite].std(0))
                    k=int(elite[-1]);winner=(f[k],arr[k:k+1])
                fit,keys,l,route,support=simulate(m,vm,z,a,base,winner[1],rails)
                reached=route[-1,0];gain=float(fit[0]-b[0]);actual_delta=reached-nominal
                row.update(predicted_utility_gain=gain,predicted_board_change_m=actual_delta.tolist(),params=winner[1][0].tolist(),
                           fitted_support=float(support[0]))
                if gain>=.018 and support[0]<1.20 and np.max(np.linalg.norm(l[:,0],axis=1))>=.17 and np.linalg.norm(actual_delta)>=.025:
                    row['distilled']=True
                    for state,action in zip(keys[:,0],l[:,0],strict=True):train.append((state,action,ident,.95))
            if not row['distilled']:
                # On achieved paid paths the straight-through control was already useful.
                for k in range(a,a+8):train.append((key(x[k],q[k],r[k],v[k],m.c),np.zeros(5),ident,1.25 if grade[1] else .7))
            meta.append(row)
    x,y,g,w=map(np.asarray,zip(*train,strict=True));valid=np.isfinite(x).all(1);x,y,g,w=x[valid],y[valid],g[valid],w[valid]
    np.savez_compressed(FIELD,x=x,y=y,g=g,w=w,home=m.c,rails=np.asarray(rails))
    quality=dict(lesson_count=int(sum(u['distilled'] for u in meta)),sources=len(set(u['id'] for u in meta if u['distilled'])),
                 lateral_support=int(sum(u['distilled'] and abs(u['starting_x'][0])>.17 for u in meta)))
    o=dict(protocol=_hash(PLAN),artifact=_hash(FIELD),fit=dyna._hash(dyna.MOD),metrics=quality,predictions=meta,cpu_s=process_time()-start)
    _write(OUT,o);print('TT452 generated direct distillation',quality,flush=True);return o


class Field:
    def __init__(self,changes=()):
        with np.load(FIELD) as f:
            self.x,self.y,self.g,self.w,self.home=(f[k] for k in ('x','y','g','w','home'))
        self.norm=np.sum(self.x**2,axis=1);self.changes=list(changes)
    def predict(self,k):
        d=np.maximum(0.,(self.norm+float(k@k)-2*self.x@k)/len(k)); i=np.argpartition(d,min(19,len(d)-1))[:20]
        z=d[i];w=np.exp(-z*6.)*self.w[i]
        action=w@self.y[i]/(.32+w.sum())
        # Independent real paid/failed effects correct optimism by context, not by changing the nominal actor globally.
        if self.changes:
            f=np.asarray([u['key'] for u in self.changes]);obs=np.asarray([u['delta'] for u in self.changes]);
            w0=np.exp(-5.*np.mean((f-k)**2,axis=1));e=float(w0@obs/(1.15+w0.sum()));factor=np.clip(.68+1.7*e,0.,1.)
            action=action*factor
        return np.clip(action,-A,A) if min(z)<.45 else np.zeros(5)


class Actor(BASE):
    def __init__(self,w,field):self.field=field;super().__init__(w)
    def begin(self):super().begin();self.rows=[];self.acted=[]
    def command(self,x,q,ref,stride,lo,hi):
        past=self.prev_q;result=super().command(x,q,ref,stride,lo,hi);u,k,p=result
        current=np.asarray(x) if x is not None else None
        if self.field is not None and current is not None and past is not None and RANGE[0]<current[1]<RANGE[1] and current[4]<-1.1:
            f=key(current,q[:5],ref[:5],q[:5]-past[:5],self.field.home)
            pred=self.field.predict(f) * float(gate(current[1]))
            v=np.clip(u[:5]+pred,np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5]),np.minimum(.8,(hi[:5]-ref[:5])/stride[:5]))
            if np.max(np.abs(v-u[:5]))>.018:
                self.acted.append(dict(tick=self.t,key=f.tolist(),raw=pred.tolist(),issued=(v-u[:5]).tolist()))
                u=u.copy();u[:5]=v
        self.rows.append([self.t,None if current is None else current.tolist(),q.tolist(),ref.tolist(),u.tolist()]);return u,k,p


def play(world,c,shot,role,field):
    built=[]
    def factory(w):
        a=Actor(w,field if not built and role=='proposal' else None);built.append(a);return a
    # Use the original TT444 choice/credit implementation byte for byte, including
    # current old decisions and public score events. The subclass only changes its own final rate.
    with (patch.object(T.b,'draw',draw),patch.object(C.core,'draw',draw),
          patch.object(T.b.old.course.old,'Feedback',factory)):
        r=T.point(world,c,shot,ENTRY,'cold','held',c['index'])
    if r['state']!='point' or len(built)!=2:raise ValueError('Incomplete original direct-point adapter')
    r.update(public=built[0].rows,changed=built[0].acted)
    r['own']=r['score']['learner'];r['far']=r['score']['opponent'];return r


def worker(cores):
    import os
    global WORLD,ENTRY
    import multiprocessing as mp
    n=mp.current_process()._identity[-1]-1 if mp.current_process()._identity else 0
    os.sched_setaffinity(0,{cores[n%len(cores)]})
    seal();ENTRY=continued.incumbent();W=T.b.world();WORLD=(W.__enter__(),W)


def physical(job):
    stage,c,shot,changes=job; field=Field(changes);a=process_time()
    b=play(WORLD[0],c,shot,'entry',field);p=play(WORLD[0],c,shot,'proposal',field)
    return dict(id=c['id'],exposure=c['exposure'],base=b,learned=p,physical_cpu_s=process_time()-a)


def run(stage,cores):
    p=seal();d=_read(OUT);f=ROOT/f'{stage}-physical.json.gz';new=[]
    if d['artifact']!=_hash(FIELD) or d['metrics']['sources']<4 or not d['metrics']['lateral_support']:
        raise ValueError('Insufficient physical-authority distillation support')
    if stage=='held':
        g=_read(ACTUAL)
        if not g['advance']:return None
        new=g['actual_learning']
    sig=None if stage=='practice' else _hash(ACTUAL)
    out=_read(f) if f.exists() else dict(protocol=_hash(PLAN),model=_hash(FIELD),actual=sig,rows=[])
    if (out['protocol'],out['model'],out['actual'])!=(_hash(PLAN),_hash(FIELD),sig):raise ValueError('Frozen role changed')
    d=p['decks'][stage];done={r['id']:r for r in out['rows']};rows=d['assessment']
    jobs=[(stage,v,d['shots'][str(v['id'])],new) for v in rows if v['id'] not in done]
    if not jobs:return out
    with get_context('spawn').Pool(len(cores),initializer=worker,initargs=(tuple(cores),)) as w:
        for z in w.imap_unordered(physical,jobs,chunksize=1):
            done[z['id']]=z;out['rows']=[done[r['id']] for r in rows if r['id'] in done];_write(f,out)
            print(stage,z['id'],z['exposure'],z['base']['own'],z['learned']['own'],len(z['learned']['changed']),flush=True)
    return out


def report(stage):
    p=seal();f=ROOT/f'{stage}-physical.json.gz';a=_read(f)
    if [z['id'] for z in a['rows']]!=[c['id'] for c in p['decks'][stage]['assessment']]:raise ValueError('Missing complete points')
    prof=dyna.early.C.mixed.h.arrival; base=[z['base'] for z in a['rows']];learned=[z['learned'] for z in a['rows']]
    s=paired.pair(base,learned);g=Counter();arr=[];roles={};effect_audit=[]
    from .tt446_late_report import profile
    for role,seq in [('base',base),('proposal',learned)]:
        for name in ('all','compact','lateral'):
            rows=[z for r,z in zip(a['rows'],seq,strict=True) if name=='all' or r['exposure']==name];cnt=Counter()
            for z in rows:cnt.update(profile(z))
            x=[r['own'] for r in rows]
            roles[role+'/'+name]=dict(scores=x,median=float(np.median(x)),five=sum(i>=5 for i in x),ten=sum(i>=10 for i in x),zeros=x.count(0),**dict(cnt))
    for r,b,z in zip(a['rows'],base,learned,strict=True):
        B={v['leg']:v for v in b['placements']['delivered']};Z={v['leg']:v for v in z['placements']['delivered']}
        strikes=[x['time'] for x in z['events'] if x['kind']=='legal_return' and x['side']==-1]
        incoming={leg:prof(z['events'],v) for leg,v in Z.items()}; changes=defaultdict_dict(z['changed'],strikes)
        for leg,tt in changes.items():
            if leg not in Z:continue
            h=Z[leg];x0=z['public'][tt[0]['tick']][1];touch=h['near_contact'] is not None;native=bool(h['near_landed'] and leg+1 in Z)
            g['changed_receipts']+=1;g['changed_lateral_visible']+=abs(x0[0])>.18;g['actually_powered']+=native
            if leg not in B or incoming[leg]!=prof(b['events'],B[leg]):continue
            strike=Z[leg]['far_contact']['time'];n=int(np.ceil(strike/MP.DT-1.e-7))
            if b['actions'][:n]!=z['actions'][:n]:continue
            y=B[leg];q=bool(y['near_landed'] and leg+1 in B);delta=int(native)-int(q)
            g['exact_power_positive']+=delta>0;g['exact_power_negative']+=delta<0
            g['new_lateral_law']+=delta>0 and r['exposure']=='lateral'
            g['new_physical_touch']+=touch and y['near_contact'] is None
            g['later_shared']+=leg>0
            effect_audit.append(dict(id=r['id'],type=r['exposure'],leg=leg,actual=capture_effect(b,z,tt),
                 touched_before=y['near_contact'] is not None,touched_after=touch,powered_before=q,powered_after=native,proof=incoming[leg]))
            for item in tt[::3]:arr.append(dict(key=item['key'],delta=delta,id=r['id']))
    wins={u['id'] for u in effect_audit if u['powered_after'] and not u['powered_before']}
    advance=bool(len(wins)>=2 and g['new_lateral_law']>=1 and g['exact_power_positive']>=g['exact_power_negative']
                 and roles['proposal/all']['median']>=roles['base/all']['median'])
    o=dict(protocol=_hash(PLAN),tape=_hash(f),roles=roles,pairs=s,real_changes=dict(g),real_effects=effect_audit,
           actual_learning=arr,advance=advance,cpu_s=sum(u['physical_cpu_s'] for u in a['rows']))
    _write(ACTUAL if stage=='practice' else ROOT/'held-results.json',o);print(stage,advance,roles,s['actual_exact'],dict(g),flush=True)
    return o


def defaultdict_dict(x,strikes):
    rows={}
    for e in x:
        i=int(np.searchsorted(strikes,e['tick']*MP.DT+1.e-7,side='right')-1)
        if i>=0:rows.setdefault(i,[]).append(e)
    return rows


def capture_effect(b,z,tt):
    rows=[]
    for h in (3,5,8):
        tick=tt[0]['tick']+h
        if tick>=min(len(b['public']),len(z['public'])):continue
        Y=dyna.board().predict([b['public'][tick][2],z['public'][tick][2]])
        rows.append(dict(clocks=h,board_displacement_m=(Y[1,:3]-Y[0,:3]).tolist()))
    return rows


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('step',choices=('seal','distill','practice','grade','held','held-grade'));a.add_argument('--cores',type=int,nargs='+',default=[1,3]);k=a.parse_args()
    if k.step=='seal':seal()
    elif k.step=='distill':make_lessons()
    elif k.step in ('practice','held'):run(k.step,k.cores)
    else:report('held' if k.step=='held-grade' else 'practice')

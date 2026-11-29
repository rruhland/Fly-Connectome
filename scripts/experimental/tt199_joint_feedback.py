"""Small episode-trained residual on ordinary direct joint control, no live truth."""
from collections import deque
from pathlib import Path

import numpy as np

from . import tt80_prospective_course as original
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt199_joint_feedback')
PLAN=ROOT/'protocol.json'; OFFLINE=ROOT/'observability.json'; POLICY=ROOT/'frozen-policy.json'
SOURCE=original.ROOT/'frozen.json.gz'
HELD=Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
PUBLIC=Path('artifacts/tt75/forward-only/fresh-stock.json.gz')
MP,COURSE,SEASON=original.course.mpc,original.course,original.season
# Cheap fixed practice and local release-disjoint validation. Every native case
# keeps its original measured launch and physically randomized scale/draw.
PRACTICE=((2,'difficult right wing'),(12,'difficult left wing'),(15,'paid low wing'),(6,'paid routine'))
CHECK=((0,'difficult low wing'),(4,'difficult transition'),(25,'paid low wing'),(17,'paid routine'))
WIDTH=14; N=5; SHAPE=(N,WIDTH); WINDOW=8; AMP=.13; PROTECT=.32
SIGMAS=(.20,.35,.53,.78); SEED=199245108
LIMITS=(.010,.077)


def envelope(p):
    if p is None or not np.isfinite(p).all():return 0.
    y=float(p[1]);z=float(p[2]);v=float(p[4]);
    if z<=.77 or z>1.30:return 0.
    unit=lambda v:float(np.clip(v,0.,1.))
    return unit((.24-y)/.40)*unit((y+1.64)/.15)*unit((-v-.90)/.85)


class History:
    def __init__(self,home):
        self.home=np.asarray(home,dtype=float)[:5];self.buffer=deque(maxlen=WINDOW)
        self.previous=np.zeros(5);self.memory=np.zeros(5)

    def observe(self,x,q,ref):
        sense=np.zeros(6) if x is None else np.asarray(x,dtype=float)
        ok=x is not None and np.isfinite(sense).all()
        self.buffer.append((ok,sense.copy(),np.asarray(q[:5]).copy(),np.asarray(ref[:5]).copy(),self.previous.copy()))
        old=[]
        for ok,z,*_ in self.buffer:
            if ok:old.append(z)
        body=self.buffer[-1]
        if len(self.buffer)<4 or len(old)<4 or not body[0]:return None
        p=body[1];recent=np.mean(old[-4:],axis=0); earlier=np.mean(old[:-3] or old[:1],axis=0)
        # Spatial and velocity sensor channels remain tied to their real optical
        # timestamps. No projected intercept, spin truth or stipulated style.
        f=np.r_[1.,(p-[0.,-.85,1.03,0.,-3.25,0.])/[.30,.80,.16,1.4,1.8,1.6],
                (recent-earlier)[[0,2,5]]/[.08,.075,1.15]]
        q0=self.buffer[-min(len(self.buffer),4)][2]
        history=np.asarray([b[4] for b in self.buffer])[-4:].mean(0)
        g=np.stack(((body[2]-self.home)/.65,(body[2]-q0)/.16,(body[3]-body[2])/.17,history),axis=1)
        out=np.c_[np.broadcast_to(f,(5,len(f))),g]
        return np.clip(out,-2.5,2.5)

    def choose(self,theta,features,gate,stock,safe):
        if features is None or gate<=0. or not np.any(theta):
            self.memory.fill(0.)
            return stock.copy()
        raw=AMP*gate*np.tanh(np.sum(theta*features,axis=1))
        self.memory=.57*raw+.43*self.memory
        use=PROTECT if safe else 1.
        return np.clip(stock+use*self.memory,-.8,.8)


class Feedback(SEASON.Player):
    def begin(self):
        super().begin()
        self.hist=History(self.ready);self.last_secure=None;self.feedback=[]
        self.features_log=[]

    def step(self,tick,eye,x,q,ref,base):
        F=self.hist.observe(x,q,ref)
        t=len(self.notes)
        stock=super().step(tick,eye,x,q,ref,base)
        if len(self.notes)>t and self.notes[-1].get('chosen') and self.notes[-1].get('robust',0)>=1:
            self.last_secure=tick
        safe=self.last_secure is not None and self.last_secure==self.tick and 0<=tick-self.tick<self.lease
        step,lo,hi=self.limits
        ordinary=command(stock,ref,step,lo,hi)
        gate=envelope(x)
        issued=self.hist.choose(self.theta,F,gate,ordinary[:5],safe)
        desired=stock
        if not np.array_equal(ordinary[:5],issued):
            # Avoid changing a single baseline floating point bit under zero theta.
            desired=stock.copy();desired[:5]=ref[:5]+step[:5]*issued
        actual=command(desired,ref,step,lo,hi)
        self.hist.previous=actual[:5].copy()
        if F is not None and gate>0.:
            self.features_log.append(dict(tick=tick,gate=gate,safe=bool(safe),
                            actual=actual.tolist(),baseline_same_state=ordinary.tolist(),
                            changed=bool(np.max(np.abs(actual-ordinary))>1e-12)))
        return desired


def command(goal,ref,stride,lo,hi):return np.clip((np.clip(goal,lo,hi)-ref)/stride,-.8,.8)


def directions():
    rng=np.random.default_rng(SEED)
    z=rng.normal(size=(3,np.prod(SHAPE))); x=np.linalg.qr(z.T)[0].T.reshape(3,*SHAPE)
    return x*np.sqrt(WIDTH)


def seal():
    b=_read(SOURCE); h=_read(HELD); used={c['id'] for c in b['cards']}
    if b['mode']!='frozen' or b['carry_sha256']!=_hash(SEASON.CARRY):raise ValueError('Need exact known competent parent')
    practice=[]; check=[]
    for data,declared in ((practice,PRACTICE),(check,CHECK)):
        for i,k in declared:
            r=b['rows'][i];c=b['cards'][i];o=r['placements']['delivered'][0]
            if not o['near_bounce'] or any(z['draw']!='random' for z in r['placements']['requested']):raise ValueError('Not ordinary actually delivered practice')
            data.append(dict(index=i,id=c['id'],role=k,archived_paid=bool(o['near_landed']),had_touch=bool(o['near_contact'])))
    j=np.random.default_rng(SEED+1); pool=[i for i,c in enumerate(h['cards']) if c['id'] not in used][:48]
    games=[]
    for i in j.choice(pool,6,replace=False):
        c=h['cards'][int(i)];r=h['rows'][int(i)]
        games.append(dict(card=dict(c,seed=int(j.integers(1,2**30)),reply_seed=int(j.integers(1,2**30))),shot=r['shot'],source_index=int(i)))
    paths=(SOURCE,HELD,PUBLIC,SEASON.CARRY,SEASON.CARRY.with_suffix('').with_suffix('.npz'),MP.BANK,COURSE.OPTIC,COURSE.PRACTICE,
           SEASON.fresh.RISK,Path(__file__),Path(__file__).with_name('tt199_native_search.py'))
    d=dict(schema='tt199-antithetic-feedback-1',sources={str(p):_hash(p) for p in paths},
        practice=practice,local_check=check,held_full=games,order=['zero','plus','minus'],directions=directions().tolist(),
        policy='70 weights, gated smooth residual of the frozen original TT80 generalist. Standard RGB-only PV, encoder/reference/issued-rate observation over eight actual controls. No path template, gait/style/intercept/seed, no native contact or plant input. Existing robust lease shrinks residual to .32, standard ±.8 and joint bounds stay fixed. Zero returns the exact stock desired array. Run fresh real RGB after each common fork.',
        amplitude='Select first trial sigma with at least .020 median and .010 minimum public-archive rate RMS, and median <=.077. Never optimize sigma from reward. Actual paired stage must change at least four precontact clocks on each sign at .010–.077 changed-clock RMS, on one difficult and one routine case.',
        practice_gate='Three fixed orthogonal antithetic directions with all four same-offer physical cases at common draw. Use only real legal score + .40 real next answer, never a touch bonus. Normalize to trial sigma, cap update, and no parameter search after seeing local check. Require at least one actual new answered miss versus stock across practice and no direction with a routine regression may contribute. Validate frozen residual on four local release-disjoint scheduled same-offer forks. A new answered hard rescue with no paid routine loss opens the six complete new independent openings and new broad reactive draws. Those whole games not used for fitting.',
        scope='No fixed action playback after the causal fork. Snapshot keeps actual plant plus its real opponent and ordinary observer/MPC history, for a prefix shared under zero. Zero actions, zero referee events, and each perturbation prefix up to its first changed action require binary equality. Authentic incoming far contact, near bounce and target require the established 1e-8 numeric event tolerance, logging every mismatch from binary equality. Full games have no conditional fixture, fork or episode stop and count all outcomes. No 100-return claim without exact independently checked tape.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,d)


def checked():
    d=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in d['sources'].items()):raise ValueError('Changed preregistered input/code')
    return d


def offline():
    d=checked(); model=_read(PUBLIC); ids={c['id'] for c in d['practice']};cases=[]
    for r in model['rows']:
        ident=r['shot']['id']
        if ident not in ids:continue
        notes=r['forward_observer']['decisions']; actions=np.asarray(r['actions'])
        policy=History(model['ready']); rows=[]
        searched={s['tick']:s for s in r['searches']}; safe_until=-1
        offer=r['placements']['delivered'][0]; far=offer['far_contact']['step']
        hit=offer['near_contact']['step'] if offer['near_contact'] else len(actions)
        for tick,(note,u) in enumerate(zip(notes,actions,strict=True)):
            if tick in searched and searched[tick].get('robust',0)>=1:safe_until=tick+5
            p=note['prior'];f=policy.observe(p,note['encoders'],note['reference']);policy.previous=u[:5]
            g=envelope(p)
            if far<=tick<hit and f is not None and g>0:rows.append((tick,f,g,u[:5].copy(),tick<safe_until))
        cases.append((ident,rows))
    if len(cases)!=len(ids) or any(len(r)<5 for i,r in cases):raise ValueError('Unobservable/offline practice approach')
    table=[]
    for sigma in SIGMAS:
        values=[]
        for a in d['directions']:
            for sign in (-1.,1.):
                for i,rows in cases:
                    model=History([0]*6); dev=[]
                    for tick,f,g,u,safe in rows:
                        x=model.choose(sign*sigma*np.asarray(a),f,g,u,safe);dev.append(x-u)
                    values.append(float(np.sqrt(np.mean(np.asarray(dev)**2))))
        summary=dict(sigma=sigma,median=float(np.median(values)),minimum=min(values),max=max(values))
        table.append(summary)
    coeff=next((v['sigma'] for v in table if .020<=v['median']<=LIMITS[1] and v['minimum']>=LIMITS[0]),None)
    result=dict(protocol=_hash(PLAN),publicSource=_hash(PUBLIC),cases=[dict(id=i,active=len(r),first=r[0][0],last=r[-1][0]) for i,r in cases],
                sigma=coeff,virtual_action_only=table,gate=bool(coeff is not None),nature='Current archived stock observations held fixed here. No closed-loop effect, mechanical result, or score is inferred.')
    _write(OFFLINE,result);print(result,flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=('seal','offline'));globals()[p.parse_args().mode]()

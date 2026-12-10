"""Teach when an actually deployable direct movement helps, ties or harms."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt558_broader_direct as B, tt558_reservation_receipt as C
from . import tt553_direct_development as D, tt553_preference_fit as F, tt546_install as camera
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt561_signed_advantage')
PLAN=ROOT/'protocol.json';TRAIN=ROOT/'observed-advantage.json.gz';RESULT=ROOT/'matched-results.json'
R=F.R;S=R.S;G=B.G
SEED=5612037
OLD=F.Player


def seal():
    P=C.verify()
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed TT561 inputs')
        return p
    later=[f for n in (556,557,559,560) for d in ROOT.parent.glob(f'tt{n}_*') for f in d.glob('**/*protocol.json')]
    avoid=set(P['exclusions'])|{r['id'] for r in P['assignments']}
    for f in later:avoid.update(G.reserved(_read(f)))
    frame=[r for r in _read(G.FRAME)['rows'] if r['visible_later_limit'] and r['id'] not in avoid]
    available=set();chosen=[];rng=np.random.default_rng(SEED)
    # Fixed depth and width blocks, with clean paid probability controls.
    groups=[('lateral','deep',False,4),('lateral','short',False,4),
            ('compact','deep',False,2),('compact','short',False,2),
            ('lateral',None,True,2),('compact',None,True,2)]
    for w,d,paid,n in groups:
        q={}
        for row in frame:
            if (row['id'] not in available and row['width']==w and row['paid']==paid and
                (d is None or row['depth']==d)):
                q.setdefault(row['id'],[]).append(row)
        if len(q)<n:raise ValueError('Need independent held receipts in every fixed stratum')
        for i in rng.choice(sorted(q),n,replace=False):
            i=int(i);line=q[i][int(rng.integers(0,len(q[i])))]
            chosen.append(line);available.add(i)
    if available.intersection(avoid):
        raise ValueError('A previously labeled release entered held')
    sources=[Path(__file__),G.PLAN,G.FRAME,B.MODEL,F.TRAIN,B.PLAN,
             B.C.RESULT,C.OUT,Path(D.__file__),Path(F.__file__),*later,
             *[Path(x['source']) for x in chosen]]
    p=dict(schema='tt561-signed-deployed-action-advantage',practice=P['assignments'],held=chosen,
       pins={str(f):_hash(f) for f in sources}, exclusions=sorted(avoid),
       method='Keep the exact TT553 stock physical prefix and stock on the next receive. The new bounded signed current '
          'motor interpolation is trained only on physically issued helpful release windows. At each of the 36 practice '
          'releases the motor map excludes all that release’s rows and uses old TT553 lessons as prior. Physically enact '
          'that deployable option and the unchanged TT553 comparator on the same actual current arrival. Compare their '
          'legality (+/-1); if both paid and physically answered compare the next actual stock return (+/-.35). '
          'Empirical ties are 0. A contrast enters the value fit only if actual command difference >.025 and measured '
          'encoder difference before either contact >=.0002 radians. Keep identical signed and censored rows separate.',
       selection='One local signed-value model, geometry-only bandwidth based on neighbors (no post-outcome threshold tune). '
          'A directly issued candidate replaces the old TT553 action only when local physically tested continuation '
          'evidence has positive signed expectation. Exact TT553 is the fallback, not a tuned projection of ties.',
       held_scope='16 later archived releases disjoint from TT553 and TT558 movement/advantage from both steps, '
          'TT556/557 roles, and TT559/560 reserved states. Held arrival itself may not enter fitting. Fixed deep/short '
          'lateral misses, compact controls and originally paid sources. Preserve all no-cut/censors. Consider fresh '
          'full teacher-free streaks only with at least two real improvements over old (at least one newly powered lateral '
          'current return), at least two physically active held cases, and no more than one previously paid outcome worsened. '
          'Real active ties and regressions reported separately; everything-zero is not a feasible result.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def distance(a,b):
    return np.sqrt(np.mean(((a-b)*F.ANCESTOR)**2,axis=-1))


def bandwidth(X,k,default=.27):
    if len(X)<=k:return default
    d=distance(X[:,None,:],X[None,:,:])
    np.fill_diagonal(d,float('inf'))
    return float(np.clip(np.median(np.sort(d,axis=1)[:,k-1]),.12,.56))


def motor_lessons(exclude=()):
    A=_read(B.MODEL)['lessons'];Z=_read(F.TRAIN)['lessons']
    return [r for r in A+Z if r['id'] not in exclude and r['value']>0 and r['samples']]


class Motor:
    def __init__(self,lessons):
        self.keys=np.asarray([r['anchor'] for r in lessons])
        self.scale=bandwidth(self.keys,3)
        self.motion=[(np.array([s['feature'] for s in r['samples']]),
                      np.array([s['delta'] for s in r['samples']])) for r in lessons]

    def context(self,k):
        d=distance(self.keys,k)
        picks=np.argsort(d)[:5]
        return [(int(i),float(np.exp(-.5*(d[i]/self.scale)**2))) for i in picks if d[i]<2.25*self.scale]

    def move(self,key,context):
        out=np.zeros(5);confidence=.20
        for j,w in context:
            F0,actions=self.motion[j]
            d=distance(F0,key)
            v=np.argsort(d)[:4];d=d[v];v=v[d<2.3*self.scale];d=d[:len(v)]
            weights=np.exp(-.5*(d/(.75*self.scale))**2)
            if len(weights):
                strength=w*float(np.max(weights));confidence+=strength
                out+=strength*(weights@actions[v])/np.sum(weights)
        return out/confidence


class Value:
    def __init__(self,receipt):
        self.X=np.asarray([r['key'] for r in receipt])
        self.Y=np.asarray([r['value'] for r in receipt])
        self.scale=bandwidth(self.X,5) if len(self.X) else .27

    def predict(self,key):
        if not len(self.X):return 0.,0
        d=distance(self.X,key);mask=d<2.25*self.scale
        w=np.exp(-.5*(d/self.scale)**2)*mask
        return float(w@self.Y/(.6+w.sum())),int(mask.sum())


class Learner:
    def __init__(self,M,mode,V=None):
        self.old=OLD('learned');self.stock=S.C.servo.Expanded('phased')
        self.M=M;self.V=V;self.mode=mode;self.t=0;self.arm=True;self.context=None
        self.prev=None;self.audit=[]

    def command(self,x,q,ref,stride,lo,hi):
        u0=self.old.command(x,q,ref,stride,lo,hi)
        _,_,_,age,target=self.stock.inputs(x,q,ref)
        u1=R.rails.limit_target(target,ref,stride,lo,hi)
        out=u0;note=None
        if x is not None and x[4]>.88:
            self.arm=True;self.context=None
        if x is not None and age==0 and self.arm and self.mode!='old':
            self.arm=False
            k=R.features(x,q,ref,u1,q if self.prev is None else self.prev)
            support=self.M.context(k)
            signed,n=(0.,0) if self.V is None else self.V.predict(k)
            use=len(support)>=2 and (self.mode=='probe' or signed>0. and n>=2)
            self.context=support if use else None
            note=dict(key=k.tolist(),motion_support=len(support),signed_value=signed,value_support=n,use=use)
        if self.context is not None and x is not None and x[4]<-.70:
            k=R.features(x,q,ref,u1,q if self.prev is None else self.prev)
            du=self.M.move(k,self.context)
            if np.any(du):
                out=u1.copy();out[:5]=R.rails.limit_signed(
                    u1[:5]+du,ref[:5],stride[:5],lo[:5],hi[:5])
        self.audit.append(dict(t=self.t,q=q.tolist(),gate=note))
        self.prev=q.copy();self.t+=1
        return out


class PrefixError(ValueError):
    pass


def physical(c,M,mode,V,expected=None,roi=True):
    source=G.point(c['source'])
    a,(cam,rig,stride,lo,hi)=S.M.WORLD[0];dt=a.control_dt
    a.launch(source['shot'],card=source['card']);a.partner.reset(seed=source['card']['seed'])
    with camera.installed(enabled=roi,wide=cam):
        eye=S.V.Interleaved(rig,dt,False)
    actor=Learner(M,mode,V);stock=S.C.servo.Expanded('phased')
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    tape=[];cut=None;prev=None;near=far=0;ended=cap=bounded=False;leg=c['leg'];cpu=process_time()
    with patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if cut and t>=cut['t']+R.CAP:
                bounded=True;break
            q=a.joints.copy();_,x,_,_,_=eye.step(t,cam,q)
            _,_,_,age,desired=stock.inputs(x,q,ref)
            u=R.rails.limit_target(desired,ref,stride,lo,hi)
            current=actor.command(x,q,ref,stride,lo,hi)
            if cut is None and c['far_tick']<=t<c['no_contact_until'] and age==0:
                if R.prefix_digest(source['events'],t)!=R.prefix_digest(a.events,t):
                    raise PrefixError('Exact native prefix differs')
                cut=dict(t=t,key=R.features(x,q,ref,u,q if prev is None else prev).tolist(),x=x.tolist(),
                    q=q.tolist(),ref=ref.tolist(),u=u.tolist(),action_prefix_sha256=digest_json(tape))
                if expected and any(cut[k]!=expected[k] for k in ('t','key','x','q','ref','u')):
                    raise PrefixError('Public cue changed from TT558 verified cut')
                if expected and cut['action_prefix_sha256']!=expected['actual_signed_prefix_sha256']:
                    raise PrefixError('Original signed controls do not match exact TT558 prefix')
            if cut is None:
                if t>=len(source['actions']) or not np.array_equal(source['actions'][t],u):
                    raise PrefixError(f'Exact stock prefix differs at {t}')
            elif near<leg+1:u=current
            tape.append(u.tolist());prev=q
            _,_,ended,cap,info=a.exchange(u,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi)
            for e in info['events']:
                if e['kind']!='legal_return':continue
                if e['side']==-1:far+=1
                elif far:near+=1
            if ended or cap or near>=leg+2:break
    ev=a.events;place=a.point_placements()
    if cut and any(p['target']!=list(S.C.plan.DRAW(source['card'],p['leg'])) for p in place['requested']):
        raise ValueError('Actual TT478 request changed')
    x=dict(card=source['card'],shot=source['shot'],events=ev,placements=place)
    # A volley can censor the intended legal receipt. Keep it in the tape.
    valid=len(place['delivered'])>leg and place['delivered'][leg]['near_bounce'] is not None
    grade=R.pair_result(x,leg) if valid else None
    same=bool(grade and grade['incoming']==c['arrived'])
    if cut and valid and not same:
        raise ValueError('Altered a preceding received ball under the same frozen prefix')
    show=actor.audit[cut['t']:] if cut else []
    return S.C.servo.util.normalize(dict(**x,role=mode,actions=tape,view=show,cut=cut,grade=grade,same_physical=same,
                bounded=bounded or cap,ended=ended,roi=roi,cpu_s=process_time()-cpu,
                stock=R.pair_result(source,leg)))


def branch(c,mode,M,V,expected=None):
    try:
        x=physical(c,M,mode,V,expected,roi=True)
    except PrefixError as err:
        x=physical(c,M,mode,V,expected,roi=False)
        x['roi_fallback_reason']=str(err)
    return x


def compare(c,a,b):
    default=dict(id=c['id'],leg=c['leg'],width=c['width'],depth=c['depth'],stock=b['stock'],
        old=a['grade'],candidate=b['grade'],key=None if b['cut'] is None else b['cut']['key'],
        cue=None,value=None,exact=False,material=False,command_max=0.,encoder_max=0.,kind='no-real-matched-outcome')
    if a['cut']!=b['cut']:
        raise ValueError('Both trial branches must enter the exact same retained public state')
    if a['cut'] is None:return default
    start=a['cut']['t'];last=min(len(a['actions']),len(b['actions']))-1
    for x in (a,b):
        D=x['placements']['delivered']
        if len(D)>c['leg'] and D[c['leg']]['near_contact'] is not None:
            t=int(np.floor(D[c['leg']]['near_contact']['time']*60.+1.e-9));last=min(last,t)
    if last>=start:
        da=np.asarray(a['actions'][start:last+1]);db=np.asarray(b['actions'][start:last+1])
        e=np.asarray([r['q'] for r in a['view'][:last-start+1]])
        f=np.asarray([r['q'] for r in b['view'][:last-start+1]])
        default['command_max']=float(np.max(abs(da-db)))
        default['encoder_max']=float(np.max(abs(e-f)))
    default['material']=default['command_max']>.025 and default['encoder_max']>=.0002
    default['cue']=next((r['gate'] for r in b['view'] if r['t']==start),None)
    if (a['bounded'] or b['bounded'] or not a['same_physical'] or not b['same_physical']):
        return default
    g,h=a['grade'],b['grade']
    if any(z['legal'] and not z['powered'] and not z['won'] or
           z['powered'] and z['next_legal'] is None for z in (g,h)):
        default['kind']='unresolved-actual-following-receive'
        return default
    value=R.compare(g,h)
    default.update(exact=True,observed_value=value)
    if default['material']:
        default.update(kind='improved' if value>0 else 'worsened' if value<0 else 'safe-active-tie',
                       value=value)
    else:
        default['kind']='nonmaterial' if not value else 'subthreshold-score-difference'
    return default


def output(stage,i,role):
    return ROOT/f'{stage}-{i:02d}-{role}.json.gz'


def lookup(stage,i,c,role,M,V,cut=None,signed_hash=None):
    f=output(stage,i,role)
    pin=dict(protocol_sha256=_hash(PLAN),training_sha256=signed_hash,source_sha256=_hash(Path(c['source'])))
    if f.exists():
        a=_read(f)
        if a['faithful_to']!=pin:
            raise ValueError('Different actor law or incoming evidence on resume')
        return a
    a=branch(c,role,M,V,cut)
    a['faithful_to']=pin;_write(f,a);return a


def course(core):
    p=seal();S.C.worker([core]);rows=[]
    for i,c in enumerate(p['practice']):
        cut=_read(B.C.output(c,'half'))['cut']
        M=Motor(motor_lessons({c['id']}))
        a=lookup('practice',i,c,'old',M,None,cut)
        b=lookup('practice',i,c,'probe',M,None,cut)
        s=compare(c,a,b)
        s['held_out_of_motion_fit']=c['id'];rows.append(s)
        _write(TRAIN,dict(protocol_sha256=_hash(PLAN),rows=rows,complete=len(rows)==len(p['practice'])))
        print('TT561 fit-out',i,c['id'],c['width'],c['depth'],s['kind'],s['value'],
              round(s['command_max'],3),round(s['encoder_max'],4),flush=True)


def held(core):
    p=seal();q=_read(TRAIN);rows=[]
    if not q['complete'] or q['protocol_sha256']!=_hash(PLAN):
        raise ValueError('Use all 36 independently executed practice contrasts')
    T=[r for r in q['rows'] if r['value'] is not None]
    if not any(x['value']>0 for x in T):
        raise ValueError('No actually beneficial issued correction to distill')
    S.C.worker([core])
    V=Value(T);M=Motor(motor_lessons());h=_hash(TRAIN)
    for i,c in enumerate(p['held']):
        a=lookup('held',i,c,'old',M,None,signed_hash=h)
        b=lookup('held',i,c,'learned',M,V,signed_hash=h)
        v=compare(c,a,b);rows.append(v)
        print('TT561 held',i,c['id'],c['width'],c['depth'],v['kind'],v['value'],flush=True)
    wins=[r for r in rows if r['value'] is not None and r['value']>0.]
    harms=[r for r in rows if r['value'] is not None and r['value']<0. and r['old']['legal']]
    wide=any(r['width']=='lateral' and r['value']==1 and r['candidate']['powered'] for r in wins)
    gate=dict(two_gains=len(wins)>=2,lateral_powered=wide,max_one_paid_harm=len(harms)<=1,
              physically_active=sum(r['material'] and r['exact'] for r in rows)>=2)
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),training_sha256=h,
        practice=dict(Counter(r['kind'] for r in q['rows'])),held=dict(Counter(r['kind'] for r in rows)),
        rows=rows,gate=gate,advance=all(gate.values())))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','course','held'));cli.add_argument('--core',type=int,default=1)
    a=cli.parse_args()
    if a.stage=='seal':seal()
    else:globals()[a.stage](a.core)

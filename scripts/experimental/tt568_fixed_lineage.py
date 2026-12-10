"""Physical same-lineage teacher responses and a wholly direct residual pupil."""
import argparse
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt38_joint_mpc as mpc, tt553_preference_fit as P, tt553_relative_practice as R,
               tt559_learner_body as historical, tt565_committed_course as newer)
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt568_fixed_lineage')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'direct-response.json'
S=R.S;MENTOR=R.mentor
SEED=5683017
WIDTHS=('compact','lateral')
SIGNS={'root':0.,'plus':1.,'minus':-1.}
DOSE=.145
PULSE=3
CAP=295


def select_cases():
    target={};pr=_read(historical.PLAN);achieved=_read(historical.RESULT)
    for w in WIDTHS:
        for paid in (False,True):
            cases=[]
            for a,r in zip(pr['cases'],achieved['rows'],strict=True):
                if a['width']!=w or a['paid']!=paid or r['known_regression']:continue
                success=r['original'] and r['original']['powered'] and r['original']['next_legal']
                if (paid and success) or (not paid and r['preferred'] is not None and r['roles'][r['preferred']]['paid']['powered']):
                    cases.append(a)
            target[w,paid]=sorted(cases,key=lambda r:digest_json([SEED,'learn',r['id']]))[:2]
            if len(target[w,paid])!=2:raise ValueError(f'Missing original factual stroke support {w}/{paid}')
    train=[dict(g,role='fit') for row in zip(*target.values()) for g in row]
    held=[];deny={c['id'] for c in pr['cases']};plan=newer.check()
    for w in WIDTHS:
        for paid in (False,True):
            cases=[]
            for i,k in enumerate(plan['deck']['train']['assessment']):
                if k['exposure']!=w or k['id'] in deny:continue
                f=newer.dest('train',i,'tt553');s=_read(f)
                for j,q in enumerate(s['points']):
                    if q['card']['id'] in deny:continue
                    for leg,(d,r) in enumerate(zip(q['placements']['delivered'],rally_outcomes(q['events']),strict=True)):
                        if leg>5 or r['legal']!=paid or not d['near_bounce'] or not d['near_contact']:continue
                        outcome=R.pair_result(q,leg)
                        if paid and (leg==0 or not outcome['powered'] or not outcome['next_legal']):continue
                        cases.append(dict(id=q['card']['id'],leg=leg,width=w,paid=paid,source=str(f),point_index=j,
                            arrival=outcome['incoming'],cut_start=d['far_contact']['step'],cut_end=d['near_contact']['step'],role='held'))
            if not cases:raise ValueError(f'Missing independent held {w}/{paid}')
            c=min(cases,key=lambda z:digest_json([SEED,'held',z['id'],z['leg']]))
            held.append(c);deny.add(c['id'])
    for i,c in enumerate(train+held):c['trial_index']=i
    return train,held


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Changed teacher, physical sources or preregistered response')
    return p


def seal():
    if PLAN.exists():return check()
    train,held=select_cases()
    course=Path('artifacts/tt562_rehearsal_course/protocol.json')
    paths=[Path(__file__),Path(mpc.__file__),P.TRAIN,Path(P.__file__),MENTOR.PLAN,MENTOR.BANK,
           historical.PLAN,historical.RESULT,newer.PLAN,newer.MODEL,S.V.CAM_CHECKPOINT,course,
           *[Path(r['source']) for r in train+held]]
    p=dict(schema='tt568-actuated-fixed-lineage-public-feedback',fit=train,held=held,
           pins={str(f):_hash(f) for f in paths},dose=DOSE,pulse_clocks=PULSE,cap=CAP,
           axis=_read(course)['prior']['axes'],
           setup='First select one ordinary accepted teacher movement on the common real learner cue. '
                 'At that identical body and camera state apply zero or one short true signed rate impulse. '
                 'Every subsequent teaching search reuses only that original root, with ±one clock timing and bounded '
                 'public-state local geometric transports. No other action family may replace it. Factual half teacher '
                 'commands, actual legal return and actual powered/following own return are recorded independently.',
           fit_rule='Two readouts of the same current observable feature field and same actuated labels. Current frozen '
                    'TT553 is always the nominal signed command on a never-seen root. Ridge absolute residual control '
                    'versus the same ridge with a common-lineage minus/plus current residual difference constraint, '
                    'using only after-pulse clocks and actual legal controlled tails. Both protect ordinary paid '
                    'examples using physically replayed unchanged zero corrections. No root capsule, ID, known target, '
                    'privileged contact signal, mode/proposal, simulator or teacher enters deployed commands.',
           advance='Among eight fitting roots require >=4 physically powered roots with a common accepted family '
                   'and both physically powered neighbors after a >=3 mrad relative body change. At least one from '
                   'each width and two originally missed roots paid in the fixed-lineage zero-body arm. If this '
                   'fails, do not fit / open the four held independent reached histories. Otherwise replace the '
                   'teacher completely with either direct response field; measure current/legal-powered '
                   'and next physically offered return versus incumbent on all four held roots. '
                   'These are causal reached-state tests, not prospectively sampled whole games.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def uid(root):return digest_json(np.asarray(root).tolist())


class Lineage:
    def __init__(self,coach):
        self.coach=coach;self.open=coach.search;self.anchor=None;self.tick=None;self.log=[]

    def __call__(self,t,x,q,ref,base):
        a=self.coach
        if self.anchor is None:
            before=len(a.notes);self.open(t,x,q,ref,base)
            if len(a.notes)>before and a.notes[-1].get('chosen') and a.best is not None:
                self.anchor=a.best.copy();self.tick=t
                self.log.append(dict(t=t,selected=a.notes[-1]['chosen'],ancestry=uid(self.anchor)))
            return
        if not a.engine.sync():return
        e=t-self.tick;N=mpc.HORIZON
        G=[self.anchor[np.clip(np.arange(N)+e+j,0,len(self.anchor)-1)].copy() for j in (0,-1,1)]
        _,_,b,_,_=a.trial(G[:1],traces=True)
        for face in (False,True):
            v=a.transport(b[0],face=face)
            if v is not None:
                v=np.clip(.62*v,-.050,.050)
                G.extend((G[0]+v,G[0]-.60*v))
        loss,ok,_,_,_=a.trial(G,long=True);valid=np.flatnonzero(ok)
        i=None
        if len(valid):
            legal=[G[k] for k in valid];robust,val=a.uncertainty(legal,loss[valid])
            tight=np.argmin(val+np.where(robust>0,0.,.5))
            i=int(valid[tight]);a.best=G[i];a.tick=t;a.lease=mpc.LEASE
        self.log.append(dict(t=t,offset=e,children=len(G),feasible=len(valid),selected=i))


def phi(x,q,ref,u,prev):
    return np.r_[1.,np.tanh(R.features(x,q,ref,u,prev))]


def direct(W,x,q,ref,stride,lo,hi,u,prev):
    if x is None or x[4]>-.85 or not -1.63<x[1]<-.48 or x[2]<.77:return u
    z=np.clip(np.asarray(W)@phi(x,q,ref,u,prev),-.60,.60)
    a=u.copy();a[:5]=R.rails.limit_signed(u[:5]+z,ref[:5],stride[:5],lo[:5],hi[:5]);return a


def acquire(p,c,role,W=None):
    old=_read(Path(c['source']))['points'][c['point_index']];a,res=S.M.WORLD[0];cam,rig,stride,lo,hi=res
    card,shot=old['card'],old['shot'];cj=c['leg']
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=S.MP.Vision(rig,a.control_dt,raw=True);eye.eye=S.MP.LearnedOptics(eye.eye,S.V.CAM_CHECKPOINT)
    pupil=P.Player('learned');base=R.rails.stock.Player('phased')
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy();prev=a.joints.copy()
    mentor=MENTOR.TEACHER if role in SIGNS else None
    memory=None;ln=None
    if mentor:
        memory=mentor.priors.digest();mentor.begin();mentor.serial=MENTOR.SERIAL+card['index'];ln=Lineage(mentor)
    guard=patch.object(mentor,'search',ln) if mentor else nullcontext()
    cut=None;issued=[];rows=[];observer=[];target_done=False;done=unresolved=False;near=far=0;t0=process_time();pattern=None
    with (patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]),guard):
        for t in range(a.max_steps):
            if cut and t>=cut['t']+CAP:unresolved=True;break
            q=a.joints.copy();x=S.MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            pre=tuple(base.prior.samples)
            u0=pupil.command(x,q,ref,stride,lo,hi);ub=base.command(x,q,ref,stride,lo,hi);u=u0.copy()
            if cut is None and c['cut_start']<=t<c['cut_end'] and base.prior.age==0:
                if R.prefix_digest(old['events'],t)!=R.prefix_digest(a.events,t):raise ValueError('Changed native prefix before first actual cue')
                cut=dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u0.tolist(),prefix=digest_json(issued))
                if mentor:mentor.samples=deque(pre,maxlen=7)
            if cut is None:
                if t>=len(old['actions']) or not np.array_equal(u0,old['actions'][t]):raise ValueError('TT553 prefix is not exact')
                if mentor:mentor.engine.observe(t,eye.eye,q,ref.copy())
            elif not target_done:
                if mentor:
                    raw=base.observed.base(x,q)
                    d=mentor.step(t,eye.eye,x,q,ref,raw);u1=R.rails.limit_target(d,ref,stride,lo,hi)
                    u=.5*(u0+u1)
                    if ln.anchor is not None and pattern is None:
                        dv=(u1-u0)[:5];span=np.max(abs(dv))
                        pattern=np.asarray(p['axis'])[:,0] if span<.05 else dv/span
                        pattern/=max(.001,np.max(abs(pattern)))
                    if pattern is not None and 0<=t-ln.tick<PULSE:
                        u[:5]=R.rails.limit_signed(u[:5]+SIGNS[role]*DOSE*pattern,ref[:5],stride[:5],lo[:5],hi[:5])
                elif W is not None:u=direct(W,x,q,ref,stride,lo,hi,u0,prev)
                if x is not None and x[4]<-.70 and -.47>x[1]>-1.65:
                    rows.append(dict(t=t,features=phi(x,q,ref,u0,prev).tolist(),q=q.tolist(),
                                     delta=(u[:5]-u0[:5]).tolist(),root_active=bool(ln and ln.anchor is not None)))
            elif mentor:mentor.engine.observe(t,eye.eye,q,ref.copy())
            if cut is not None:observer.append(dict(t=t,x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist()))
            issued.append(u.tolist());prev=q
            _,_,done,cap,info=a.exchange(u,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            for e in info['events']:
                if e['kind']!='legal_return':continue
                if e['side']==-1:far+=1
                elif far:near+=1
            target_done=near>=cj+1
            if done or cap or near>=cj+2:
                unresolved=bool(cap);break
    if mentor and mentor.priors.digest()!=memory:raise ValueError('Acquisition changed frozen teacher memory')
    z=dict(role=role,card=card,shot=shot,leg=cj,cut=cut,actions=issued,events=a.events,placements=a.point_placements(),
           observed=observer,examples=rows,root=None if ln is None or ln.anchor is None else uid(ln.anchor),
           root_tick=None if ln is None else ln.tick,stage=None if ln is None else ln.log,
           pulse_pattern=None if pattern is None else pattern.tolist(),terminal=bool(done),censored=unresolved,cpu=process_time()-t0)
    z.update(target=R.pair_result(z,cj),original=R.pair_result(old,cj))
    z['exact']=bool(z['target'] and z['target']['incoming']==z['original']['incoming']==c['arrival'])
    if not z['exact'] or z['censored']:raise ValueError(f"Unresolved or mismatched native receipt {c['id']}/{role}")
    return S.C.servo.util.normalize(z)


def dest(c,role):return ROOT/f"{c['role']}-{c['trial_index']:02}-{role}.json.gz"


def measure(c,a,b):
    if a['cut']!=b['cut'] or a['root']!=b['root'] or a['root_tick']!=b['root_tick']:
        raise ValueError('Different first physical state or root in paired probe')
    t=a['root_tick']
    if t is None:return 0.
    j=t-a['cut']['t']
    ak=np.asarray([v['q'][:5] for v in a['observed'][j:j+7]])
    bk=np.asarray([v['q'][:5] for v in b['observed'][j:j+7]])
    n=min(len(ak),len(bk))
    return float(np.linalg.norm(ak[:n]-bk[:n],axis=1).max(initial=0.))


def departure(q):
    # Public post-contact measurement for diagnosis only. No departure is imputed.
    a=[r['x'][3:6] for r in q['observed'] if r['x'] is not None and r['x'][4]>.65 and -1.67<r['x'][1]<-.69]
    return None if len(a)<2 else np.median(np.asarray(a[:3]),axis=0).tolist()


def play(stage,core,part):
    p=check();groups=p[stage];m=_read(MODEL) if stage=='held' else None
    if m is not None and (not m['advance'] or m['protocol']!=_hash(PLAN)):raise ValueError('No verified common-lineage authority')
    with S.C.speed.fast_court():
        MENTOR.worker([core],'teacher' if stage=='fit' else 'direct')
        for c in groups:
            if c['trial_index']%2!=part:continue
            roles=(('root','plus','minus','stock') if c['paid'] else ('root','plus','minus')) if stage=='fit' else ('stock','absolute','paired')
            for role in roles:
                f=dest(c,role)
                if not f.exists():_write(f,dict(acquire(p,c,role,None if m is None or role=='stock' else m[role]),protocol=_hash(PLAN)))
                q=_read(f)
                print('TT568',stage,c['id'],c['leg']+1,role,q['target']['legal'],q['target']['powered'],
                      q['target']['next_legal'],q['root_tick'],round(q['cpu'],2),flush=True)


def fit():
    p=check();rows=[];axis_a=[];axis_b=[];gain_a=[];gain_b=[]
    for c in p['fit']:
        g={r:_read(dest(c,r)) for r in SIGNS};r,a,b=[g[k] for k in ('root','plus','minus')]
        spread=measure(c,a,b);measure(c,r,a)
        good=bool(r['root'] and spread>=.003 and all(q['target']['powered'] for q in g.values()))
        vals=[dict(role=k,outcome=q['target'],departure=departure(q),root=q['root_tick'],cpu=q['cpu']) for k,q in g.items()]
        rows.append(dict(id=c['id'],width=c['width'],prior_paid=c['paid'],usable=good,body_span=spread,branches=vals))
        if c['paid']:
            v=_read(dest(c,'stock'))['examples'];n=max(1.,np.sqrt(len(v)))
            axis_a.extend(np.asarray(q['features'])/n for q in v);axis_b.extend(np.zeros(5)for _ in v)
        if not good:continue
        t=int(r['root_tick'])+PULSE
        for q in g.values():
            v=[z for z in q['examples'] if z['t']>=t];n=max(1.,np.sqrt(3.*len(v)))
            axis_a.extend(np.asarray(z['features'])/n for z in v);axis_b.extend(np.asarray(z['delta'])/n for z in v)
        left={q['t']:q for q in a['examples'] if q['t']>=t};right={q['t']:q for q in b['examples'] if q['t']>=t}
        clocks=sorted(left.keys() & right.keys());n=max(1.,np.sqrt(len(clocks)))
        for j in clocks:
            gain_a.append((np.asarray(left[j]['features'])-right[j]['features'])/n)
            gain_b.append((np.asarray(left[j]['delta'])-right[j]['delta'])/n)
    passed=sum(r['usable'] for r in rows)>=4 and sum(r['usable'] and not r['prior_paid'] for r in rows)>=2 and all(
               any(r['usable'] and r['width']==w for r in rows)for w in WIDTHS)
    m=dict(protocol=_hash(PLAN),advance=passed,usable=sum(r['usable'] for r in rows),rows=rows)
    if passed:
        A,B=np.asarray(axis_a),np.asarray(axis_b);X,Y=np.asarray(gain_a),np.asarray(gain_b)
        m['absolute']=np.linalg.solve(A.T@A+.5*np.eye(A.shape[1]),A.T@B).T.tolist()
        m['paired']=np.linalg.solve(A.T@A+12.*X.T@X+.5*np.eye(A.shape[1]),A.T@B+12.*X.T@Y).T.tolist()
    _write(MODEL,m);print('TT568 measured authority',passed,[(r['id'],r['usable'],r['body_span'],[q['outcome']['legal'] for q in r['branches']])for r in rows],flush=True)


def report():
    p=check();out=[]
    for c in p['held']:
        roles={r:_read(dest(c,r))for r in ('stock','absolute','paired')}
        if any(x['cut']!=roles['stock']['cut'] for x in roles.values()):raise ValueError('Held true initial states differ')
        out.append(dict(id=c['id'],width=c['width'],old_paid=c['paid'],test={r:dict(target=q['target'],exit=departure(q),
            changed=sum(max(abs(np.asarray(a['delta'])))>.025 for a in q['examples']),cpu=q['cpu']) for r,q in roles.items()}))
    _write(ROOT/'held-results.json',dict(protocol=_hash(PLAN),model=_hash(MODEL),rows=out));print(out,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','play','fit','report'))
    a.add_argument('--kind',choices=('fit','held'),default='fit');a.add_argument('--core',type=int,default=3)
    a.add_argument('--part',type=int,default=0);o=a.parse_args()
    if o.stage=='seal':p=seal();print(_hash(PLAN),[(q['id'],q['leg'],q['paid'])for q in p['fit']],flush=True)
    elif o.stage=='play':play(o.kind,o.core,o.part)
    else:globals()[o.stage]()

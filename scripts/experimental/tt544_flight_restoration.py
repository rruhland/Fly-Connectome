"""Estimate current joint-to-flight authority before learning flight-restoring feedback."""
from argparse import ArgumentParser
from copy import copy,deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt537_dense_streaks as S,tt533_coupled_course as restore
from . import tt511_departure_action as motor,tt462_streak_match as match
from .tt44_paired_credit import State
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt544_flight_restoration')
PLAN=ROOT/'protocol.json'
CASESEED=5441214
C,M,MP=S.C,S.M,S.MP
D=10
AMPLITUDE=.44
BODY=.36
ACTIONS=dict(zero=(0.,0.),speed_p=(AMPLITUDE,0.),speed_m=(-AMPLITUDE,0.),
             face_p=(0.,AMPLITUDE),face_m=(0.,-AMPLITUDE))
CAP=240
MOTOR_MIN=.12
EFFECT_MIN=.16
RANK_MIN=.11


def take_id(c):return digest_json([CASESEED,c['id'],c['leg'],c['path']])


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    rows=[]
    for f in sorted(S.ROOT.glob('streak-*-shutter.json.gz')):
        z=_read(f)
        if not z['complete']:raise ValueError('Only closed measured roots')
        for j,p in enumerate(z['points']):
            if len(p['actions'])>1100:continue
            a=rally_outcomes(p['events'])
            for i,d in enumerate(p['placements']['delivered']):
                if i>4 or not d['near_bounce'] or not d['near_contact']:continue
                rows.append(dict(id=p['card']['id'],width=p['card']['exposure'],path=str(f),point=j,leg=i,
                    legal=a[i]['legal'],powered=a[i]['powered'],
                    next_paid=i+1<len(a) and a[i+1]['legal'],
                    clause=None if a[i]['legal'] else p['terminal']['reason']))
    out=[];used=set()
    def select(role,width,n):
        pool=[c for c in rows if c['width']==width and ((c['legal'] and c['next_paid']) if role!='natural' else not c['legal'])]
        for c in sorted(pool,key=lambda z:(z['leg']==0,take_id(z))):
            if c['id'] in used:continue
            used.add(c['id']);out.append(dict(c,role=role));n-=1
            if not n:return
        raise ValueError(f'Lack distinct {role} {width}')
    for role,n in [('train',3),('authority',2),('natural',2)]:
        for width in ('compact','lateral'):select(role,width,n)
    for i,c in enumerate(out):c.update(index=i,body_sign=-1 if i%2 else 1)
    plan=dict(schema='tt544-observed-flight-disturbance-rejection',cases=out,
        motor_min=MOTOR_MIN,outgoing_min_mps=EFFECT_MIN,sensitivity_singular_floor=RANK_MIN,
        amplitudes=dict(body=BODY,one_control=AMPLITUDE),seed=CASESEED,work_limit_clock=CAP,
        optical='Identical TT537 shutter for every command. Stereo measured outbound velocity and observed y=-.65 plane '
                'after outward turn, no estimated or synthetic flight when unobserved. Equal clock receipt matching native evaluator only.',
        mechanism='First accepted inward public exposure with y<-.96 m after the selected received ball: one purposefully changed '
                  'preparation command alters actual body. At first accepted inward public exposure between -1.38 and -1.24m, '
                  'from the same disturbed body, test a single current signed speed or face command. Thereafter pure ordinary TT503. '
                  'No stored stroke or second manipulated action in any branch. Native diagnostics only delimit physical facts.',
        inverse='Six train and four release-disjoint authority roots with paid next return. Physical baseline arc retained per root. '
                'Regress three signed measured velocity components from actual feasible two-axis current actions. Gates for signed '
                'effect magnitude/rank and leave-group-out no-change comparator before executing inverse. If admitted, fit a shared '
                'bounded present public camera+body direct action via one ridge solve for the measured training arc error. '
                'No desired trajectory, prior response library, planner, reward, future index or native clock at deployment.',
        gate='Require paired material speed and pitch motor channels on at least four training and three authority roots, '
             'observable two-axis rank above .11 on >=3 training and >=2 authority roots, >=3 authority roots with both '
             'observable material signed axes, >=70% cosine-sign agreement against a zero effect across held axes, '
             'and <=.9 times zero-change RMSE on release-held signed outgoing deltas. Do not extend impulse duration or dose.',
        transfer='If the gate clears play untreated stock+learned on four withheld real naturally failed receipts with no prep disturbance, '
                 'and on independently held disturbed roots. Require retaining old paid and matching more actual first+next '
                 'returns before requesting fresh whole streaks. Full game inputs require no disturbance or outcome target.',
        pins={str(f):_hash(f) for f in [Path(__file__),Path(S.__file__),S.PLAN,S.QUOTA,Path(motor.__file__),
             C.servo.phase.WEIGHTS,*sorted({Path(c['path']) for c in out})]})
    _write(PLAN,plan);return plan


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Sealed TT544 input changed')
    return p


def vectors(x,q):
    mapper,_=motor.body.body()
    _,n,j,jn=motor.geometry(mapper,q)
    s=1. if n@(-np.asarray(x[3:]))>=0. else -1.
    n*=s;jn*=s
    up=np.array([0.,0.,1.])-n*n[2]
    up/=max(.1,np.linalg.norm(up))
    b=np.cross(n,up)
    F=motor.axes(x)
    matrix=np.r_[F@j/.015, np.array([up@jn,b@jn])/.07]
    aim=np.zeros((5,2));aim[:3,0]=F@n;aim[3,1]=1.
    result=np.linalg.solve(matrix.T@matrix+.06*np.eye(5),matrix.T@aim)
    return result/np.maximum(.001,np.linalg.norm(result,axis=0,ord=np.inf))


def state_feature(x,q,ref,prev):
    vel=(np.asarray(q)-prev)*60
    error=np.asarray(ref)-q
    return np.r_[1.,np.tanh(x[0]/.20),np.tanh((x[2]-1.04)/.12),np.tanh(x[3]/.9),
          np.tanh((x[4]+3.5)/1.1),np.tanh(x[5]/1.4), np.tanh(vel[0]/3.3),
          np.tanh(vel[3]/4.2),np.tanh(error[3]/.15),np.tanh(error[4]/.18)]


def clone_sense(sense):
    out=copy(sense)
    out.K=sense.K.copy();out.K_odd=sense.K_odd.copy()
    out.count=sense.count.copy()
    out.latencies={0:[],1:[]}
    for key in ['base','odd']:
        obj=getattr(sense,key)
        setattr(out,key,deepcopy(obj))
    return out


class Run:
    def __init__(self,p):
        a,res=M.WORLD[0];_,rig,_,_,_=res
        a.launch(p['shot'],card=p['card']);a.partner.reset(seed=p['card']['seed'])
        self.actor=C.servo.phase.Player('phased')
        self.sense=S.Shutter(rig,a.control_dt,True)
        self.ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
        self.t=0;self.rows=[];self.prev=a.joints.copy()
        self.done=False;self.capped=False
        self.read()

    def read(self):
        a,res=M.WORLD[0];camera,*_=res
        self.q=a.joints.copy()
        _,self.x,use,age,alternate=self.sense.step(self.t,camera,self.q)
        self.age=alternate if use else age

    def snapshot(self):
        a,_=M.WORLD[0]
        return dict(native=State(a),helpers=restore.freeze_helpers(),color=a.model.geom_rgba.copy(),runner=self.fork())

    def fork(self):
        y=copy(self);y.actor=motor.clone(self.actor);y.sense=clone_sense(self.sense)
        y.ref=self.ref.copy();y.prev=self.prev.copy();y.rows=list(self.rows)
        return y

    def cmd(self,slot=None):
        a,res=M.WORLD[0];_,_,stride,lo,hi=res
        base=self.actor.command(self.x,self.q,self.ref,stride,lo,hi)
        u=base.copy()
        K=None
        if slot is not None:
            K=vectors(self.x,self.q)
            if np.any(slot):
                u[:5]=np.clip(u[:5]+K@slot,np.maximum(-.8,(lo-self.ref)[:5]/stride[:5]),
                                            np.minimum(.8,(hi-self.ref)[:5]/stride[:5]))
        row=dict(t=self.t,x=None if self.x is None else self.x.tolist(),q=self.q.tolist(),
                 ref=self.ref.tolist(),u=u.tolist(),u_base=base.tolist(),age=self.age,
                 axes=None if K is None else K.tolist())
        self.rows.append(row)
        _,_,self.done,self.capped,_=a.exchange(u,MP.FAR_COMMAND)
        self.ref=np.clip(self.ref+stride*u,lo,hi)
        self.prev=self.q.copy();self.t+=1
        if not(self.done or self.capped):self.read()
        return row


def load(s):
    a,_=M.WORLD[0]
    s['native'].restore(a);restore.restore_helpers(s['helpers']);a.model.geom_rgba[:]=s['color']
    return s['runner'].fork()


def early(y):
    return y.x is not None and y.x[4]<-1.05 and -1.14<y.x[1]<-.96 and y.age is not None and abs(y.age)<1.e-8


def late(y):
    return y.x is not None and y.x[4]<-1.05 and -1.38<y.x[1]<-1.24 and y.age is not None and abs(y.age)<1.e-8


def cue(c,p,y):
    # Native timing delimits which *archived receipt is enrolled*. The
    # actual cue used within that receipt is entirely observed.
    d=p['placements']['delivered'][c['leg']]
    limit=d['near_contact']['time']*60.
    start=d['far_contact']['time']*60.
    while y.t<limit and not (y.done or y.capped):
        if y.t>start and early(y):return y
        r=y.cmd()
        if r['u']!=p['actions'][r['t']]:raise ValueError(f'Original shutter prefix diverges at {r["t"]}')
    return None


def interval(c,y,slot=None):
    last=y.t
    while y.t<last+18 and not(y.done or y.capped):
        if late(y):return y
        y.cmd(slot)
        slot=None
    return None


def settle(c,p,y,slot,phase):
    a,_=M.WORLD[0];start=y.t;leg=c['leg'];f=state_feature(y.x,y.q,y.ref,y.prev)
    basis=motor.axes(y.x)
    action=y.cmd(slot)
    for j in range(CAP-1):
        rr=rally_outcomes(a.events)
        if y.done or y.capped or len(rr)>leg+1 and rr[leg+1]['reward'] is not None:break
        y.cmd()
    rr=rally_outcomes(a.events);ev=list(a.events);pl=a.point_placements();now=pl['delivered'][leg] if len(pl['delivered'])>leg else None
    expected=p['placements']['delivered'][leg]
    incoming=S.V.T.origin.arrival(ev,now) if now and now['near_bounce'] else None
    want=S.V.T.origin.arrival(p['events'],expected)
    if incoming!=want:raise ValueError('Branch changed the actual scheduled incoming ball')
    st=pl['delivered'][leg+1]['far_contact']['time']*60. if len(pl['delivered'])>leg+1 else y.t
    seen=C.obs_departure([(t['t'],t['x']) for t in y.rows],start,st)
    output=None if seen['v'] is None else (basis@np.asarray(seen['v'])).tolist()
    E=np.asarray(action['axes'])
    du=np.asarray(action['u'])[:5]-action['u_base'][:5]
    applied=np.linalg.lstsq(E,du,rcond=None)[0]
    expected_full=p['actions'][:len(y.rows)]
    if phase=='unperturbed' and [w['u'] for w in y.rows]!=expected_full:
        raise ValueError('Unperturbed shutter controls changed')
    return dict(phase=phase,phi=f.tolist(),frame=basis.tolist(),at=action,
                material_rate=float(max(abs(du))),actual_rate=du.tolist(),actual_components=applied.tolist(),
                off_plane_rate=float(max(abs(du-E@applied))),incoming=incoming,
                outcome=rr[leg] if len(rr)>leg else None,next=rr[leg+1] if len(rr)>leg+1 else None,
                output=output,observed=seen,events=ev,placements=pl,rows=y.rows,
                truncated=not(y.done or len(rr)>leg+1 and rr[leg+1]['reward'] is not None))


def root(c):
    p=_read(Path(c['path']))['points'][c['point']]
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        before=cue(c,p,Run(p));t=process_time()
        if before is None:return dict(case=c,status='no_public_prep',cpu_s=process_time()-t)
        initial=before.snapshot()
        first=interval(c,before)
        if first is None:return dict(case=c,status='no_public_action_cue',cpu_s=process_time()-t)
        good=settle(c,p,first,np.zeros(2),'unperturbed')
        print('TT544 actual target',c['id'],c['leg'],good['at']['t'],good['output'],good['outcome'],flush=True)
        before=load(initial)
        dealt=interval(c,before,np.array([.7,.7])*BODY*c['body_sign'])
        if dealt is None:return dict(case=c,status='disturbance_lost_cue',nominal=good,cpu_s=process_time()-t)
        altered=dealt.snapshot()
        out={}
        for k,v in ACTIONS.items():
            out[k]=settle(c,p,load(altered),np.asarray(v),k)
        full=dict(case=c,nominal=good,options=out,status='resolved',cpu_s=process_time()-t)
        digest=lambda r:digest_json([r['at'][k] for k in ('t','q','ref','x','age')])
        if len({digest(v) for v in out.values()})!=1:raise ValueError('Unequal public state inside action comparison')
        return full


def local(d):
    if d['status']!='resolved':return None
    O=d['options'];zero=O['zero']
    cols=[];effects=[];authority=[];q=np.asarray(zero['at']['q'])
    for kind in ('speed','face'):
        a,b=[O[kind+k] for k in ('_p','_m')]
        cols.append(np.asarray(a['actual_components'])-b['actual_components'])
        effects.append(None if a['output'] is None or b['output'] is None else np.asarray(a['output'])-b['output'])
        authority.append(min(a['material_rate'],b['material_rate']))
    A=np.asarray(cols).T
    span=float(np.linalg.svd(A,compute_uv=False)[-1])
    if any(x is None for x in effects):Y=None;J=None
    else:
        Y=np.asarray(effects).T
        J=Y@np.linalg.pinv(A)
    return dict(case=d['case'],spanned=span,actual_signed_authority=authority,A=A,Y=Y,J=J,
                q_sep_rad=float(np.linalg.norm(q-d['nominal']['at']['q'])),
                contact_paid=[v['outcome'] is not None and v['outcome']['legal'] for v in O.values()],
                departures=sum(v['output'] is not None for v in O.values()))


def good_loc(r):
    return r is not None and r['J'] is not None and r['spanned']>=MOTOR_MIN and min(r['actual_signed_authority'])>=MOTOR_MIN


def report():
    p=check()
    paths=[ROOT/f"case-{c['index']:02d}.json.gz" for c in p['cases'] if c['role']!='natural']
    R=[_read(f) for f in paths if f.exists()]
    L=[local(d) for d in R]
    train=[r for r in L if good_loc(r) and r['case']['role']=='train']
    held=[r for r in L if good_loc(r) and r['case']['role']=='authority']
    J=np.mean([t['J'] for t in train],axis=0) if train else None
    eligible=[]
    for h in held:
        material=np.linalg.norm(h['Y'],axis=0)>=EFFECT_MIN
        if np.all(material):
            predicted=J@h['A'] if J is not None else np.zeros_like(h['Y'])
            eligible.append(dict(id=h['case']['id'],signed=np.sum(predicted*h['Y'],axis=0)>0.,
                                 truth=h['Y'],predicted=predicted))
    ratios=None if not eligible else float(np.sqrt(sum(np.sum((v['truth']-v['predicted'])**2) for v in eligible)/
                                                      sum(np.sum(v['truth']**2) for v in eligible)))
    acc=None if not eligible else float(np.mean([v['signed'] for v in eligible]))
    rnk=lambda L:sum(np.linalg.svd(v['Y'],compute_uv=False)[-1]>=RANK_MIN for v in L)
    advance=len(R)==len(paths) and len(train)>=4 and len(held)>=3 and rnk(train)>=3 and rnk(held)>=2 and len(eligible)>=3 and ratios<=.9 and acc>=.70
    d=dict(n=len(R),target=len(paths),resolved=sum(r is not None for r in L),axis_training=len(train),axis_authority=len(held),
           rank_training=rnk(train),rank_authority=rnk(held),both_material_held=len(eligible),
           released_out_ratio=ratios,released_out_sign_accuracy=acc,advance=advance,rows=L,held=eligible)
    _write(ROOT/'authority.json',C.servo.util.normalize(d))
    print('TT544 authority', {k:v for k,v in d.items() if k not in ['rows','held']},flush=True)
    return d


def native(core,index):
    p=check();C.worker([core])
    for c in p['cases']:
        if c['role']=='natural' or index is not None and c['index']!=index:continue
        f=ROOT/f"case-{c['index']:02d}.json.gz"
        if f.exists():continue
        a=root(c);_write(f,C.servo.util.normalize(a));z=local(a)
        print('TT544 physical',c['id'],c['leg'],c['role'],a['status'],
              '-' if z is None else dict(span=z['spanned'],motor=z['actual_signed_authority'],q=z['q_sep_rad'],
                                       departures=z['departures'],effect=None if z['Y'] is None else z['Y'].tolist()),flush=True)
        report()


if __name__=='__main__':
    pa=ArgumentParser(description=__doc__)
    pa.add_argument('stage',choices=('seal','native','report'))
    pa.add_argument('--core',type=int,default=2)
    pa.add_argument('--index',type=int)
    a=pa.parse_args()
    if a.stage=='seal':print([(c['index'],c['id'],c['role'],c['width'],c['leg']) for c in seal()['cases']],flush=True)
    elif a.stage=='native':native(a.core,a.index)
    else:report()

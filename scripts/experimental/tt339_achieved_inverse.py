"""Relabel real public motion by what it attained; test motor inverse on disjoint physical endpoints."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import tt302_original_stereo_replay as stereo, tt326_supported_left_course as common
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt339_achieved_inverse')
PLAN=ROOT/'protocol.json'
ENDPOINT=ROOT/'endpoint-results.json'
FIT=ROOT/'inverse-fit.npz'
DT=1/60.
LANES=5
H=(6,9,12)
H_TEST=9
N_TEST=8
LAMBDA=.07
SEED='TT339|'
ROLES=('all','paid','servo','persist')


def streams(v):
    f=stereo.ROOT/(stereo.key(v)+'.json.gz')
    doc=_read(stereo.SOURCES[v['source']]); row=doc['rows'][v['i']]; q=_read(f)
    if not q['same_events_placements_score'] or row['shot']['id']!=v['id']:
        raise ValueError('Public motion stream is not an exact original control reissue')
    # Never load geometric blade fields appended after the six public encoders.
    joints=np.asarray([z[1:7] for z in q['encoder_blade']],float)
    optical=np.asarray([z[1] if z[1] is not None else [np.nan]*6 for z in q['public_estimate']],float)
    u=np.asarray(row['actions'],float)
    if not len(joints)==len(optical)==len(u):
        raise ValueError('Mismatched public clocks')
    # Use only scoring messages fields, no ball/paddle data or native contact/time.
    scoring=[(e['side'],e['time']) for e in row['events'] if e['kind']=='legal_return']
    return dict(f=f,row=row,doc=doc,card=doc['cards'][v['i']],q=joints,x=optical,u=u,score_messages=scoring)


def setup_ref(data,stride,limits):
    q, u=data['q'],data['u']
    ref=np.empty_like(q)
    ref[0]=data['doc']['ready']
    for k in range(len(q)-1):
        ref[k+1]=np.clip(ref[k]+stride*u[k],*limits)
    return ref


def public_rewards(data):
    """Clock intervals use published post-bounce legal scores only, never a contact witness."""
    paid=np.zeros(len(data['q']),dtype=bool)
    messages=data['score_messages']
    for i,(side,clock) in enumerate(messages):
        if side!=-1 or i+1==len(messages) or messages[i+1][0]!=1:
            continue
        begin=max(0,int(np.ceil(clock/DT-1.e-8)))
        end=min(len(paid),int(np.floor(messages[i+1][1]/DT+1.e-8))+1)
        paid[begin:end]=True
    return paid


def cues(q,dq,ref,last,g,dg,h):
    tau=max(h*DT,DT)
    err=g-q
    return np.clip(np.r_[1., q/.8,dq/3.,(ref-q)/.12,last/.8,
                     err/.25,err/(tau*3.),dg/3.,(dg-dq)/3.,h/12.,
                     (err/tau-dq)/3.],-4.,4.)


def dataset(d,ref):
    q=d['q'][:,:LANES];u=d['u'][:,:LANES];x=d['x']
    velocity=(q[1:]-q[:-1])/DT; mask=public_rewards(d)
    rows=[]; labels=[]; good=[]
    for h in H:
        end=np.arange(2,len(q)-h)
        moving=(np.max(abs(q[end+h]-q[end]),axis=1)>.035)|(np.max(abs(velocity[end+h-1]),axis=1)>.4)
        # Allow ordinary moving encoder intervals before/after camera loss as well.
        for i in end[moving]:
            rows.append(cues(q[i],velocity[i-1],ref[i,:LANES],u[i-1],q[i+h],velocity[i+h-1],h))
            labels.append(u[i]); good.append(mask[i] and mask[i+h])
    return np.asarray(rows),np.asarray(labels),np.asarray(good,bool)


def fit_incrementally(streams_, ref_constants):
    lhs={}; rhs={}; log=[]; bounds={}
    for v,d in streams_:
        ref=setup_ref(d,*ref_constants)
        X,Y,paid=dataset(d,ref)
        if not len(Y):
            log.append(dict(id=v['id'],moving=0,public_paid=0));continue
        for name, m in (('all',np.ones(len(Y), bool)),('paid', paid)):
            if not m.any():continue
            a,b=X[m],Y[m]
            # Equal influence of each original distinct release, not its longest point or densest track.
            lhs[name]=lhs.get(name,np.zeros((a.shape[1],a.shape[1])))+a.T@a/len(a)
            rhs[name]=rhs.get(name,np.zeros((a.shape[1],LANES)))+a.T@b/len(a)
            if name not in bounds:bounds[name]=[a.min(0),a.max(0)]
            else:bounds[name]=[np.minimum(bounds[name][0],a.min(0)),np.maximum(bounds[name][1],a.max(0))]
        log.append(dict(id=v['id'],moving=len(Y),public_paid=int(sum(paid))))
    W={k:np.linalg.solve(v + np.eye(len(v))*LAMBDA,rhs[k]) for k,v in lhs.items()}
    return W,log,bounds,{k:(lhs[k],rhs[k]) for k in lhs}


def exact_controls(a):
    ids=a._arm_ids[1][2]
    span=a.control_dt/a.model.opt.timestep
    return a._joint_increments[ids]*span, (a._joint_low[ids],a._joint_high[ids])


def endpoint_choices(d):
    q=d['q'][:,:LANES];x=d['x'];h=H_TEST;v=(q[1:]-q[:-1])/DT
    kk=np.arange(2,len(q)-h)
    valid=np.isfinite(x[kk]).all(1)&np.isfinite(x[kk+h]).all(1)&(x[kk,4]<-.9)&(x[kk+h,4]<-.9)
    valid&=(x[kk,1]<-.40)&(x[kk,1]>-1.32)
    delta=np.linalg.norm(q[kk+h]-q[kk],axis=1)
    valid&=(delta>=.13)&(delta<=.55)&(np.linalg.norm(v[kk+h-1],axis=1)>.32)
    return kk[valid]


def seal():
    if PLAN.exists():return checked()
    source=[v for v in _read(stereo.PLAN)['roster'] if v['source'].endswith('-live')]
    source.sort(key=lambda c:sha256((SEED+str(c['id'])).encode()).hexdigest())
    available=[(v,streams(v)) for v in source]
    held=[];train=[]
    for v,d in available:
        gates=endpoint_choices(d)
        if len(gates) and len(held)<N_TEST:
            choose=min(gates,key=lambda i:sha256(f'{SEED}{v["id"]}|{int(i)}'.encode()).hexdigest())
            held.append(dict(**v,tick=int(choose),h=H_TEST))
        else:train.append(v)
    if len(held)<N_TEST or len(train)<12:raise ValueError('Too few independent attained public endpoints')
    fixed={stereo.PLAN,Path(__file__),Path(common.old.driver.__file__),stereo.OPTIC,
           common.OP.ATLAS,common.OP.ROUTES,*stereo.SOURCES.values(),*[d['f'] for _,d in available]}
    p=dict(train=train,held=held,horizon_choices=H,lambda_release_weighted=LAMBDA,
          source_pins={str(f):_hash(f) for f in sorted(fixed)}, acquired_context='All public achieved motion or control-fit from '
          'public scoreboard-paid forward interval only. Scores are not dynamics labels for the all model. '
          'No contact point, native timing, oracle trajectory, optical blade pose or future raw flight is a learner feature.',
          held_physics='First eight independent release hashes with a nine-tick fully public inbound moving encoder '
          'window (0.13-0.55 rad vector travel), then select window by independent hash. Body repeats source commands '
          'to that exact achieved start. Goal is originally attained q and observed finite-difference rate at end. '
          'Try frozen all vs paid-only regression, plain fixed encoder-error rate servo, and persistence of last '
          'issued control. Go no further on this panel without real endpoint authority.',
          gate='Across both independent median encoder endpoint position and rate errors, all-transitions inverse '
          'must improve over the strongest simple comparator and achieve lower combined error than both simple '
          'controls on >=5/8 releases. It must improve vs paid-only on both aggregate endpoint errors too. '
          'This is attained-body calibration, not a scored or assumed feasible paddle stroke. No hyperparameter sweep.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT339 endpoint roster',[(v['id'],v['tick']) for v in held],'training n',len(train),flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['source_pins'].items()):raise ValueError('Release or learner input provenance changed')
    return p


def command(role, W, q,dq,ref,last,g,dg,h,stride):
    if role in W:
        return np.clip(cues(q,dq,ref,last,g,dg,h)@W[role],-.8,.8)
    if role=='persist':return last
    # Fixed endpoint servo, uses same public target/rate/deadline without learned inverse.
    tau=max(h*DT,DT)
    desired=np.clip(.78*(g-q)/tau+.22*dg,-3.5,3.5)
    guide=q+DT*desired+.045*(desired-dq)
    return np.clip((guide-ref)/stride,-.8,.8)


def play(v,data,role,W):
    i=v['tick'];h=v['h'];q=data['q'];g=q[i+h,:LANES]; dg=(q[i+h,:LANES]-q[i+h-1,:LANES])/DT
    start=process_time()
    with (common.old.centered(data['doc']['ready']),common.old.driver.enabled(),closing(common.OP.arena()) as a):
        a.launch(data['row']['shot'],card=data['card']);a.partner.reset(seed=data['card']['seed'])
        stride,lim=exact_controls(a)
        refs=setup_ref(data,stride,lim)
        for t in range(i):a.exchange(data['u'][t],np.zeros(5))
        if not np.allclose(a.joints,q[i],rtol=0,atol=1e-10):
            raise ValueError(f'Actual original encoder start did not replay at {v["id"]}')
        pr=q[i-1].copy();ref=refs[i].copy();prior=data['u'][i-1,:LANES].copy()
        traj=[]; hold=prior.copy()
        for j in range(h):
            now=a.joints.copy();u=(data['u'][i+j] if role=='recorded' else data['u'][i-1]).copy()
            if role!='recorded':
                u[:LANES]=command(role,W,now[:LANES],(now[:LANES]-pr[:LANES])/DT,ref[:LANES],
                                prior if role!='persist' else hold,g,dg,h-j,stride[:LANES])
            pr=now;prior=u[:LANES].copy()
            ref=np.clip(ref+stride*u,*lim)
            _,_,done,trunc,_=a.exchange(u,np.zeros(5)); traj.append([u.tolist(),a.joints.copy().tolist()])
            if done or trunc:break
        reached=a.joints.copy()[:LANES];rate=(reached-pr[:LANES])/DT
        if role=='recorded' and (len(traj)!=h or not np.allclose(reached,g,rtol=0,atol=1e-10)
                or not np.allclose(rate,dg,rtol=0,atol=1e-8)):
            raise ValueError('Original achieved endpoint did not replay without policy change')
        rms=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
        aerr=rms(reached-g);verr=rms(rate-dg)
        return dict(role=role,id=v['id'],start_got=q[i,:LANES].tolist(),requested_q=g.tolist(),requested_dq=dg.tolist(),
                    got_q=reached.tolist(),got_dq=rate.tolist(),horizon_finished=len(traj)==h,steps=traj,
                    axis_rms_rad=aerr,axis_rms_rate_rad_s=verr,loss=aerr/.04+verr/.7,cpu_s=process_time()-start)


def run():
    p=seal();source=[(v,streams(v)) for v in p['train']]
    with closing(common.OP.arena()) as a:
        constants=exact_controls(a)
    W, training,bounds, stats=fit_incrementally(source,constants)
    np.savez_compressed(FIT,**W,**{f'{k}_G':v[0] for k,v in stats.items()},
                **{f'{k}_B':v[1] for k,v in stats.items()},**{f'{k}_bounds':np.array(v) for k,v in bounds.items()})
    rows=[]
    for v in p['held']:
        data=streams(v); out={k:play(v,data,k,W) for k in ('recorded',*ROLES)}
        rows.append(dict(id=v['id'],tick=v['tick'],historical_public_paid=bool(public_rewards(data)[v['tick']]),
                         roles=out))
        print('TT339 exact endpoint',v['id'],{k:(round(z['axis_rms_rad'],3), round(z['axis_rms_rate_rad_s'],3)) for k,z in out.items()},flush=True)
        _write(ENDPOINT,dict(plan=_hash(PLAN),fit=_hash(FIT),training=training,rows=rows,complete=False))
    metrics={k:{metric:float(np.median([r['roles'][k][metric] for r in rows]))
               for metric in ('axis_rms_rad','axis_rms_rate_rad_s','loss')} for k in ROLES}
    successes=sum(all(r['roles']['all']['loss']<r['roles'][k]['loss'] for k in ('servo','persist')) for r in rows)
    passes=successes>=5 and all(metrics['all'][m]<min(metrics[k][m] for k in ('paid','servo','persist'))
                      for m in ('axis_rms_rad','axis_rms_rate_rad_s')) and all(r['roles']['all']['horizon_finished'] for r in rows)
    _write(ENDPOINT,dict(plan=_hash(PLAN),fit=_hash(FIT),training=training,rows=rows,complete=True,
                          median_endpoint_metrics=metrics,all_beats_both_simple_on=successes,opens_table_trial=bool(passes)))
    print('TT339 actual authority gate',passes,successes,metrics,flush=True)


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('step',choices=('seal','run'));k=s.parse_args().step
    seal() if k=='seal' else run()

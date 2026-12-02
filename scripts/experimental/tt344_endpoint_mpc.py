"""Bounded physical endpoint check of short learned forward-model control."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import os

import numpy as np

from . import tt339_achieved_inverse as inverse, tt341_headless_prefix as share
from . import tt340_middle_low_practice as unseen, tt344_forward_control as model
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt344_endpoint_mpc')
PLAN=ROOT/'protocol.json'
FIT=ROOT/'forward-model.npz'
BASE=('recorded','all','paid','servo','persist')
NEW=('forward_all','forward_paid')
DT=inverse.DT
MARGIN=.10
H=inverse.H_TEST


def held_stream(v):
    tape=_read(unseen.tape('ordinary-live'))
    j=next(i for i,c in enumerate(tape['cards']) if c['id']==v['id'])
    row=tape['rows'][j];f=Path(row['tt340_public']['path']);pub=_read(f)
    if (_hash(f)!=row['tt340_public']['sha256'] or pub['card']!=tape['cards'][j]
            or pub['role']!='ordinary-live' or pub['physical_command_sha256']!=digest_json(row['actions'])):
        raise ValueError('The independent original captured physical stream changed')
    x,q,u,r=[],[],[],[]
    for i,packet in enumerate(pub['controls']):
        tick,y,enc,cmd,ref=packet
        if tick!=i or cmd!=row['actions'][i]:
            raise ValueError('TT340 public joint tape clock or signed action changed')
        x.append(y if y is not None else np.full(6,np.nan));q.append(enc);u.append(cmd);r.append(ref)
    return dict(doc=tape,row=row,card=pub['card'],f=f,q=np.asarray(q),x=np.asarray(x),u=np.asarray(u),
                archived_reference=np.asarray(r),score_messages=pub['official_legal_scores'])


def seal():
    old=inverse.checked();benchmark=_read(share.ROOT/'results.json')
    orig=_read(inverse.ENDPOINT)
    if not orig['complete'] or not benchmark['accepted'] or orig['fit']!=_hash(inverse.FIT):
        raise ValueError('Existing endpoint baseline and independent COW proof must be complete')
    fresh=unseen.confirm('ordinary-live')
    denied=set(v['id'] for v in old['train']+old['held'])
    independent=[]
    for c,r in zip(fresh['cards'],fresh['rows'],strict=True):
        if c['id'] in denied:
            raise ValueError('The new physical endpoint validation must exclude every earlier fit or control release')
        d=held_stream(c)
        possible=inverse.endpoint_choices(d)
        v=dict(id=c['id'],h=H,eligible_clock_count=len(possible),f=str(d['f']),commands=len(d['u']))
        if len(possible):
            v['tick']=int(min(possible,key=lambda i:sha256(f'TT344|{c["id"]}|{i}'.encode()).hexdigest()))
        independent.append(v)
    inputs=(inverse.PLAN,inverse.ENDPOINT,inverse.FIT,share.ROOT/'results.json',unseen.tape('ordinary-live'),
            unseen.PLAN,*[Path(s['f']) for s in independent],Path(model.__file__),Path(__file__))
    p=dict(schema='tt344-fixed-forward-model-terminal-physical-check-v1',train=old['train'],retro=old['held'],
           unseen=independent,pins={str(f):_hash(f) for f in inputs},
           fit='Same earlier distinct TT339 training tapes, fit one controller-clock ahead encoder-secant response '
               'as a pose-conditioned affine function of q, measured rate, current reference error, issued input and '
               'previous input. Equal release weights. Both all transitions and public-paid selection, no motion/outcome '
               'filter on the all model. Own current encoders and reference only, no nominal MuJoCo in learned response.',
           controller='Fix affine coefficients locally then solve a bounded 6–12-tick least-squares control problem '
               'under actual accumulated reference rails and normalized rates. Each given trial has the original '
               'nine-tick goal and budget; only first bounded action issues, then measured q and rate replan. '
               'No future encoder input except the declared physical endpoint target. Motion/slew penalties fixed.',
           steps=dict(retro='Retrospective mechanism contrast on the same eight TT339 diagnostic episodes, '
                           'actual recorded and four ordinary/simple controllers reissued as exact controls. '
                           'One warmed physical prefix and sequential copy-on-write children.',
                      unseen='Before any test, reserve all eight original TT340 ordinary-live releases. A published '
                             'optical/encoder eligibility gate is exactly TT339’s; use one deterministic hash-selected '
                             'independent endpoint per eligible source. Keep all ineligible counts. No physics scoring trial.'),
           runtime=dict(phase_controls=H,regularization=model.RIDGE,motion_weight=model.MOTION_WEIGHT,
                        slew_weight=model.SLEW_WEIGHT,solve_max_iterations=model.MAX_ITERATIONS),
           gate=dict(shadow='Retro all-model median endpoint-coordinate and rate rollout RMSE under actual old commands '
                            'must both beat raw velocity extrapolation, before plant tests.',
                     real='All-transition model must reduce both median actual joint position and terminal rate error '
                          'at least ten percent vs strongest of unchanged old roles in that metric. '
                          'Win combined over all old roles on at least five unique assignments, all endpoints complete. '
                          'A paid-only result does not pass the claimed all-transition gate.',
                     independent='Apply the same criteria on the eligible frozen unseen window subset, require >=5 '
                                 'eligible independent releases without replacements; stop here even if it passes.'))
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists():
        if digest_json(_read(PLAN))!=digest_json(p):
            raise ValueError('Sealed diagnostic and independent acquisition assignment changed')
    else:
        _write(PLAN,p)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('Fixed dynamics inputs or implementation changed')
    return p


def fit(p):
    t=process_time()
    from contextlib import closing
    with closing(inverse.common.OP.arena()) as a:
        constants=inverse.exact_controls(a)
    rows=[]
    for v in p['train']:
        z=inverse.streams(v)
        ref=inverse.setup_ref(z,*constants)
        rows.append((v['id'],*model.transition_rows(z['q'],ref,z['u'],z['doc']['ready'],inverse.public_rewards(z))))
    W,G,T,ledger=model.accumulative(rows)
    with FIT.open('wb') as f:
        np.savez_compressed(f,**W,**{n+'_gram':x for n,x in G.items()},
                            **{n+'_targets':x for n,x in T.items()})
    _write(ROOT/'fit.json',dict(protocol_sha256=_hash(PLAN),fit_sha256=_hash(FIT),
                               rows=ledger,process_cpu_s=process_time()-t))
    return W,constants


def rms(z):
    return float(np.sqrt(np.mean(np.asarray(z)**2)))


def check_forward(p,W,constants):
    stride,(lo,hi)=constants
    checks=[]
    for v in p['retro']:
        z=inverse.streams(v)
        i,h=v['tick'],v['h'];q=z['q'][:,:5];u=z['u'][:,:5]
        ref=inverse.setup_ref(z,*constants)[:,:5]
        g=q[i+h];rate=(g-q[i+h-1])/DT
        got={}
        dq=(q[i]-q[i-1])/DT
        for role,w in W.items():
            actual,d=model.forecast(w,q[i],dq,ref[i],u[i-1],u[i:i+h],np.asarray(z['doc']['ready'])[:5],
                                    stride[:5],lo[:5],hi[:5])
            got[role]=[rms(actual-g),rms(d-rate)]
        got['constant_rate']=[rms(q[i]+h*DT*dq-g),rms(dq-rate)]
        checks.append(dict(id=v['id'],held_public_target_error=got))
    stats={k:np.median([r['held_public_target_error'][k] for r in checks],axis=0).tolist()
           for k in ('all','paid','constant_rate')}
    opened=bool(np.all(np.asarray(stats['all'])<stats['constant_rate']))
    _write(ROOT/'forecast.json',dict(protocol_sha256=_hash(PLAN),fit_sha256=_hash(FIT),
                              expected_source_sequence_only=True,held_median=stats,rows=checks,opens_retro=opened))
    print('TT344 forecast',stats,'gate',opened,flush=True)
    return opened


def branch(v,data,role,inverted,weights,a,stride,lim,reference):
    if role in BASE:
        return share.suffix(v,data,role,inverted,a,stride,lim,reference)
    i,h=v['tick'],v['h'];q=data['q'];u0=data['u']
    g=q[i+h,:5];dg=(g-q[i+h-1,:5])/DT
    pr=q[i-1].copy();ref=reference.copy();prior=u0[i-1,:5].copy()
    ready=np.asarray(data['doc']['ready'])[:5]
    steps=[];cost=[];status=[]
    start=share.state(a)
    for j in range(h):
        now=a.joints.copy()
        stamp=process_time(),perf_counter()
        proposed,stat=model.select(weights[role.removeprefix('forward_')],now[:5],(now[:5]-pr[:5])/DT,ref[:5],
                      prior,g,dg,ready,stride[:5],lim[0][:5],lim[1][:5],h-j)
        cost.append([process_time()-stamp[0],perf_counter()-stamp[1]])
        status.append(stat)
        # Numerically guarded real actuator command, gripper unchanged.
        u=u0[i-1].copy();u[:5]=np.clip(proposed[0],-.8,.8)
        pr=now;prior=u[:5].copy()
        ref=np.clip(ref+stride*u,*lim)
        _,_,done,trunc,_=a.exchange(u,np.zeros(5))
        steps.append([u.tolist(),a.joints.copy().tolist()])
        if done or trunc:break
    end=a.joints.copy()[:5];qdot=(end-pr[:5])/DT
    x,y=rms(end-g),rms(qdot-dg)
    metrics=dict(role=role,id=v['id'],got_q=end.tolist(),got_dq=qdot.tolist(),horizon_finished=len(steps)==h,
                 steps=steps,axis_rms_rad=x,axis_rms_rate_rad_s=y,loss=x/.04+y/.7)
    return dict(metrics=metrics,start_native_sha256=start,result_final_native_sha256=share.state(a),events=a.events,
                per_command_solve_cpu_wall_s=cost,solver_status=status)


def evaluate(stage,p,W):
    folder=ROOT/stage;folder.mkdir(exist_ok=True)
    docket=p[stage];prior={r['id']:r['roles'] for r in _read(inverse.ENDPOINT)['rows']} if stage=='retro' else {}
    with np.load(inverse.FIT,allow_pickle=False) as z:
        legacy={name:z[name] for name in ('all','paid')}
    rows=[]
    for v in docket:
        i=v['id'];f=folder/f'{i}.json'
        if 'tick' not in v:
            rows.append(dict(id=i,eligible=False,eligible_clock_count=v['eligible_clock_count']))
            continue
        if f.exists():
            reuse=_read(f)
            if reuse['parent']!=_hash(PLAN) or reuse['fit']!=_hash(FIT) or reuse['spec']!=v:
                raise ValueError('Do not resume a changed native endpoint')
            rows.append(reuse)
            continue
        data=(inverse.streams if stage=='retro' else held_stream)(v)
        z={};time={}
        cpu,wall=process_time(),perf_counter()
        with share.prefix(v,data) as args:
            prep_cpu,prep_wall=process_time()-cpu,perf_counter()-wall
            s=share.state(args[0])
            if stage=='unseen' and not np.allclose(data['archived_reference'][v['tick']],args[3],atol=1.e-10,rtol=0):
                raise ValueError('Did not restore real ordinary TT340 command reference at the boundary')
            for role in (*BASE,*NEW):
                z[role],time[role]=share.serial_child(branch,v,data,role,legacy,W,*args)
                if s!=share.state(args[0]) or s!=z[role]['start_native_sha256']:
                    raise ValueError('Did not start each real controller on identical physical state')
        if stage=='retro' and not all(share.verified(prior[i][k],z[k]['metrics']) for k in BASE):
            raise ValueError('Retrospective controls did not match original achieved TT339 physics')
        if not z['recorded']['metrics']['horizon_finished'] or not (
            z['recorded']['metrics']['axis_rms_rad']<1e-10 and z['recorded']['metrics']['axis_rms_rate_rad_s']<1.e-8):
            raise ValueError('Requested endpoint not verified reachable by actual issued reference')
        parent,elapsed=process_time()-cpu,perf_counter()-wall
        charge=sum(t['user_s']+t['system_s'] for t in time.values())
        record=dict(id=i,eligible=True,spec=v,parent=_hash(PLAN),fit=_hash(FIT),roles=z,
                    timing=dict(prefix_cpu_s=prep_cpu,prefix_wall_s=prep_wall,parent_cpu_s=parent,
                        role_process_children=time,child_cpu_s=charge,total_cpu_s=parent+charge,total_wall_s=elapsed))
        _write(f,record)
        rows.append(record)
        print('TT344',stage,i,{k:[round(z[k]['metrics'][n],4) for n in ('axis_rms_rad','axis_rms_rate_rad_s')]
                             for k in (*BASE[1:],*NEW)},flush=True)
    return rows


def report(stage,rows):
    used=[r for r in rows if r['eligible']]
    if not used:return dict(accepted=False,eligibility=0,assigned=len(rows))
    metrics={}
    for k in (*BASE[1:],*NEW):
        x=[r['roles'][k]['metrics'] for r in used]
        metrics[k]={n:float(np.median([q[n] for q in x])) for n in ('axis_rms_rad','axis_rms_rate_rad_s','loss')}
    win=[r['id'] for r in used if all(r['roles']['forward_all']['metrics']['loss']<r['roles'][k]['metrics']['loss']
                                   for k in BASE[1:])]
    a=metrics['forward_all']
    gate=len(win)>=5 and all(a[k]<=(1-MARGIN)*min(metrics[m][k] for m in BASE[1:])
                            for k in ('axis_rms_rad','axis_rms_rate_rad_s')) and all(
                                  r['roles']['forward_all']['metrics']['horizon_finished'] for r in used)
    doses={k:{'clock_samples':sum(len(r['roles'][k]['per_command_solve_cpu_wall_s']) for r in used),
              'p95_cpu_ms':float(np.quantile([1000*u[0] for r in used for u in r['roles'][k]['per_command_solve_cpu_wall_s']],.95)),
              'p95_wall_ms':float(np.quantile([1000*u[1] for r in used for u in r['roles'][k]['per_command_solve_cpu_wall_s']],.95)),
              'qp_axes':sum(a['branch']=='qp' for r in used for all_ in r['roles'][k]['solver_status'] for a in all_)}
           for k in NEW}
    z=dict(parent=_hash(PLAN),fit=_hash(FIT),stage=stage,accepted=bool(gate),assigned=len(rows),eligibility=len(used),
           ineligible=[r['id'] for r in rows if not r['eligible']],median=metrics,all_combined_winners=win,
           cpu=sum(r['timing']['total_cpu_s'] for r in used),wall=sum(r['timing']['total_wall_s'] for r in used),
           compute_per_joint_control=doses,receipts={str(r['id']):_hash(ROOT/stage/f"{r['id']}.json") for r in used})
    _write(ROOT/f'{stage}-results.json',z)
    print('TT344',stage,metrics,'qualifies',gate,flush=True)
    return z


def run():
    share.check_worker()
    p=seal()
    if FIT.exists():
        d=_read(ROOT/'fit.json')
        if d['protocol_sha256']!=_hash(PLAN) or d['fit_sha256']!=_hash(FIT):
            raise ValueError('Fitted response changed after sealing')
        with np.load(FIT,allow_pickle=False) as z:
            W={k:z[k] for k in ('all','paid')}
        shadow=_read(ROOT/'forecast.json')
        good=bool(shadow['opens_retro'] and shadow['protocol_sha256']==_hash(PLAN) and shadow['fit_sha256']==_hash(FIT))
    else:
        W,c=fit(p);good=check_forward(p,W,c)
    if good:
        actual=report('retro',evaluate('retro',p,W))
        if actual['accepted']:
            report('unseen',evaluate('unseen',p,W))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','run'))
    {'seal':seal,'run':run}[cli.parse_args().stage]()

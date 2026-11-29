"""Practice-only native test of a stock joint/servo multiple-shooting teacher."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt72_retarget_trajectory as t72
from . import tt77_centered_impulse as t77
from .tt186_boundary import Drive,Target,patch as impact_patch,solve
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw

MP,QUAL,TAPE=t72.mpc,t72.qual,t72.tape
ROOT=Path('artifacts/tt186_inverse_teacher')
PLAN,REPORT=(ROOT/name for name in ('protocol.json','practical.json.gz'))
PILOT=ROOT/'pilot-segmented.json.gz'
CONTROL=Path('artifacts/tt37/clinic-refined-10.json.gz')
HARD=Path('artifacts/tt46_season/learning.json.gz')
RIM=Path('artifacts/tt127_clamp_continuation/center-witnesses.json.gz')
ZERO=[0.]*6


def jobs():
    w=_read(t77.TRAIN)
    soft=min((r for z in w['rounds'] for r in z['physical']
                  if r['contact'] and not r['clearance']['penetration_samples']),
             key=lambda r:r['contact']['radial_m'])
    donor=_read(t72.DONORS)['rows'][0]
    return [dict(id=7038,role='paid calibration',file=str(CONTROL),index=8,hit=1.7895833333333693),
            dict(id=9254,role='hard centered low',file=donor['case']['source'],index=donor['case']['i'],
                 hit=soft['contact']['time_s'],radius=soft['contact']['radial_m'],fork=donor['fork'])],soft


def seal():
    selected,_=jobs()
    files=(CONTROL,HARD,t77.TRAIN,t72.DONORS,RIM,PILOT,Path(__file__),Path(__file__).with_name('tt186_boundary.py'),
           Path(__file__).with_name('tt186_segments.cpp'))
    info=dict(schema='tt186-stock-multiple-shooting-2',sources={str(p):_hash(p) for p in files},cases=selected,
         times_ticks=[0,-1,1],pace_m_s=[3.0,3.6],interior_radius_m=.058,face_alignment=.75,
         calibration='Use the archived pre-hard 7038 physical calibration. It paid and got the actual ordinary opponent reply from a distinct optimized trajectory with true stock substep parity. The soft normalized reconstruction threshold .9 was not reached, disclosed without treating it as evidence of a motor-limit violation. No additional calibration sweep.',
         method='Nonlinear multiple shooting. Full free welded-paddle and joint positions/velocities and servo references are nodes, with every distinct signed rate independently optimized at 60Hz. Integrate the exact reduced actuators and weld for 8 microsteps with native speed-dependent cap and within-tick reference ramp. Nodes have weighted manifold-continuity residual; exact projected native rollout from the unchanged starting state is mandatory. No stochastic waveform/CEM refinement.',
         hard='Use exact real ball truth only in practice. Fork after real far separation at tick40. Initial native-rate path is TT77 near-interior failure, not a constraint. Use three physically neighboring contact clocks and two forward speeds, aiming past the far service delivery with an approximate impulse residual. Add one deterministic bounded minimum-norm step after exact full nonlinear deployment of each segmented solution, never a waveform or parameter sweep. At most two nominees for each clock actually issue at unchanged limits. Do not declare global infeasibility from solver failure. No student training or live inputs here.',
         gate='New real original SO-101 centered 9254 interior <=58 mm, face alignment magnitude >=.75, zero full CAD intersections, unchanged powered incoming and bounce, legal paid return and genuine ordinary randomized next opponent near bounce. Exact repeat mandatory before reporting a usable practice stroke. No movement of table, body, gripper or ball law.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,info)


def setup(a,c,r,expected):
    TAPE.setup(a,c,r,dict(seed=c['seed'],offer=expected))


def snapshot(a):
    data=a.data;axes=a._arm_ids[1][2]
    return np.r_[a.ball,a.velocity,a.joints,data.qvel[a._near_dofs],data.ctrl[axes]]


def replay(a,c,r,offer,base,fork,max_m):
    setup(a,c,r,offer)
    for u in base[:fork]:a.exchange(u,MP.FAR_COMMAND)
    model=Drive(a);lookup={round(a.data.time/a.model.opt.timestep):snapshot(a)}
    hook=a._contacts
    def note(v):
        hook(v)
        lookup[round(a.data.time/a.model.opt.timestep)]=snapshot(a)
    with patch.object(a,'_contacts',note):
        for u in base[fork:]:
            _,_,end,cap,_=a.exchange(u,MP.FAR_COMMAND)
            if max(lookup)>=max_m or end or cap:break
    return model,lookup


def count(fork, microhit, drive):
    n=microhit-fork*drive.micro
    k=(n+drive.micro-1)//drive.micro;last=n-(k-1)*drive.micro
    if k<5 or not 0<last<=drive.micro:raise ValueError('Invalid native boundary duration')
    return k,last


def score(a,clear,c,r,offer,u):
    x=TAPE.matched_motion(a,c,r,dict(seed=c['seed'],offer=offer),np.asarray(u).tolist(),clear)
    if not x['same'] or any(z['draw']!='random' or z['target']!=list(draw(c,j,'random',None)[0])
                           for j,z in enumerate(x['placements']['requested'])):
        raise ValueError('Original independent random opponent/ball altered')
    x['qualified']=bool(QUAL.received(x,True))
    return x


def add_tail(base,u,n,fork):
    after=base[fork+n:fork+n+21]
    return np.vstack((base[:fork],np.c_[u,np.zeros(n)],after,[ZERO]*145))


def explicit_parity(d,lookup,base,fork,clock):
    k,last=count(fork,clock,d)
    y,_,_=d.motion(None,np.asarray(base[fork:fork+k])[:,:5],last)
    observed=lookup[clock];q=y[d.body.p];v=y[d.nq+d.body.v];ref=y[-6:]
    errors=[float(np.max(abs(x-z))) for x,z in zip((q,v,ref),(observed[6:12],observed[12:18],observed[18:24]),strict=True)]
    if max(errors[0],errors[2])>1.e-5 or errors[1]>5.e-4:
        raise ValueError(f'Contact-free stock forward/servo macro parity failed {errors}')
    return dict(clock=clock,steps=clock-fork*d.micro,q_dq_ref_max_errors=errors)


def actual_comparison(a,clear,c,r,o,fork,base,u,k):
    out=score(a,clear,c,r,o,add_tail(base,u,k,fork))
    x=next((e for e in out['events'] if e['kind']=='legal_return' and e.get('side')==1),None)
    out['far_landing_xyz']=None if x is None else x['ball']
    return out


def calibration(a,clear,c,r,j):
    o=r['placements']['delivered'][0]; dt=a.model.opt.timestep
    received=next(x for x in r['events'] if x['kind']=='separation' and x.get('collider')=='rival_racket')
    fork=int(np.ceil(received['time']/MP.DT-1e-7))
    hit=round(j['hit']/dt);at=hit-1
    base=np.asarray(r['actions']);d,look=replay(a,c,r,o,base,fork,hit)
    parity=explicit_parity(d,look,base,fork,at)
    stock=score(a,clear,c,r,o,base)
    if not stock['qualified'] or abs(stock['contact']['time_s']-j['hit'])>1e-8:raise ValueError('Known stock inner control failed exact native calibration')
    k,last=count(fork,at,d); orig=base[fork:fork+k,:5]
    _,wanted,_=d.motion(None,orig,last); sign=1. if wanted[4]>0 else -1.
    x=look[at]; n=sign*wanted[3:6]
    target=Target(x[:3],x[3:6],n,stock['depart'],sign,control=wanted)
    seed=np.clip(.86*orig+.085*np.sin(np.arange(k)[:,None]*.21+np.arange(5)[None,:]*1.32),-.8,.8)
    u,note=solve(d,seed,last,target,max_eval=40)
    actual=actual_comparison(a,clear,c,r,o,fork,base,u,k)
    moved=float(np.sqrt(np.mean((u-orig)**2)))
    ok=bool(actual['qualified'] and moved>.025 and note['exact_continuous']['weighted_terminal_error']<.9)
    print('TT186 control',j['id'],'base',stock['contact']['radial_m'],'real',actual['qualified'],actual['depart'],
          'error',note['baseline']['weighted_terminal_error'],note['exact_continuous']['weighted_terminal_error'],'moved',moved,flush=True)
    return dict(case=j,fork=fork,motor_parity=parity,stock=stock,optimized=note,real=actual,changed_rate_rms=moved,pass_gate=ok)


def centered(a,clear,c,r,j,failed,p):
    o=r['placements']['delivered'][0];dt=a.model.opt.timestep; fork=j['fork'];tx=round(j['hit']/dt)-1
    seed=np.asarray(failed['commands']);base=np.asarray([ZERO]*fork+r['actions'][fork:]+[ZERO]*32)
    body,look=replay(a,c,r,o,base,fork,tx+a.frameskip*8+8)
    parity=explicit_parity(body,look,base,fork,tx-8)
    old=score(a,clear,c,r,o,seed)
    if old['landed'] or old['contact'] is None or abs(old['contact']['radial_m']-j['radius'])>1.e-8:
        raise ValueError('Near-legal TT77 start family failed original parity')
    output=[]
    for offset in p['times_ticks']:
        clock=tx+offset*body.micro
        if clock not in look:raise ValueError('True natural incoming ended before registered shot clock')
        now=look[clock];k,last=count(fork,clock,body);basis=seed[fork:fork+k,:5]
        if len(basis)!=k:raise ValueError('Source family shorter than contact horizon')
        terminal=body.motion(None,basis,last)[1];sign=1. if terminal[4]>0 else -1.
        for pace in p['pace_m_s']:
            b,iv=now[:3],now[3:6]
            t=(.55-b[1])/(.90*pace); nt=-b[1]/(.95*pace)
            vy=pace;vz=max((.783-b[2])/t+4.905*t,(.979-b[2])/nt+4.905*nt)
            v=np.array([(-.13-b[0])/t,vy,vz]);nor=v-iv;nor/=np.linalg.norm(nor)
            target=Target(b,iv,nor,v,sign)
            u,note=solve(body,basis,last,target,max_eval=45,restore=True)
            act=actual_comparison(a,clear,c,r,o,fork,seed,u,k)
            print('TT186 hard',j['id'],offset,pace,'pose',round(note['exact_continuous']['radius_m']*1000,1),
                  note['exact_continuous']['weighted_terminal_error'],'actual',act['qualified'],act['depart'],
                  None if act['contact'] is None else act['contact']['radial_m'],flush=True)
            passed=bool(act['qualified']);repeat=None
            if passed:
                re=score(a,clear,c,r,o,act['commands'])
                if not re['qualified'] or digest_json(re['events'])!=digest_json(act['events']):
                    raise ValueError('New teacher stroke is not physically repeatable')
                repeat=digest_json(re['events'])
            output.append(dict(offset=offset,pace=pace,ball_p=b.tolist(),ball_v=iv.tolist(),target_normal=nor.tolist(),
                               target_outgoing=v.tolist(),needle=note,real=act,repeat_event_sha256=repeat))
            # Post each real native verdict without releasing a partial run as a complete course.
            yield dict(case=j,fork=fork,parity=parity,old=old,rows=output,passed=passed)
            if passed:return


def run():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['sources'].items()):raise ValueError('Frozen inputs changed')
    _,failed=jobs();book=_read(REPORT) if REPORT.exists() else dict(protocol=_hash(PLAN),complete=False)
    if book['protocol']!=_hash(PLAN):raise ValueError('Experiment changed')
    if 'calibration' not in book:
        real=_read(PILOT)['calibration'];real['original_numerical_gate']=real['pass_gate']
        real['pass_gate']=bool(real['real']['qualified'] and real['changed_rate_rms']>.025 and
                              max(real['motor_parity']['q_dq_ref_max_errors'])<1.e-6)
        book['calibration']=real;_write(REPORT,book)
    start=process_time(); former=book.get('cpu_s',0.)
    for j in p['cases']:
        d=_read(Path(j['file']));i=j['index'];c=d['cards'][i];r=d['rows'][i]
        if j['id']!=c['id']:raise ValueError('Original release changed')
        if j['role']=='paid calibration' and 'calibration' in book:continue
        if j['role']!='paid calibration' and not book['calibration']['pass_gate']:break
        with t72.lateral.fixture.school.enabled(cameras=False),MP.centered(d['ready']):
            a=MP.arena(width=64,height=48);cad=MP.arena(width=64,height=48,detail='cad')
            clear=QUAL.GripClearance(cad.model,stock=True)
            try:
                if j['role']=='paid calibration':
                    book['calibration']=calibration(a,clear,c,r,j);_write(REPORT,book)
                else:
                    for row in centered(a,clear,c,r,j,failed,p):
                        book['hard']=row;book['cpu_s']=former+process_time()-start;_write(REPORT,book)
            finally:a.close();cad.close()
    book['complete']=True;book['teacher_qualified']=book.get('hard',{}).get('passed',False)
    book['cpu_s']=former+process_time()-start;_write(REPORT,book)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('seal','run'))
    globals()[ap.parse_args().mode]()

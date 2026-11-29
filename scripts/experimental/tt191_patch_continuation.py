"""Try inward tangential transport of an already answered native stock impact."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import lsq_linear

from . import tt186_practice as hard
from .tt186_boundary import Drive
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt191_stock_branches')
PLAN,OUT=(ROOT / p for p in ('transport.protocol.json','transport.json.gz'))
WITNESS=Path('artifacts/tt127_clamp_continuation/center-witnesses.json.gz')
SOURCE=Path('artifacts/tt46_season/learning.json.gz')
SOURCE_ROW=10
HOME_FROM=40
RADIUS=.058
SIZE=.007
TERMINAL_WEIGHTS=np.r_[np.full(3,170.),np.full(3,13.),np.full(3,3.5),np.full(3,.05)]


def bases():
    r=_read(WITNESS)['rows'];r=[x for x in r if x['id']==9254 and hard.QUAL.received(x['physical'])]
    return [min([x for x in r if x['arm']==tag],key=lambda z:z['physical']['contact']['radial_m']) for tag in ('direct','walked')]


def seal():
    r=bases(); input=(WITNESS,SOURCE,Path(__file__),Path('scripts/experimental/tt186_boundary.py'))
    data=dict(schema='tt191-preserve-native-patch-tangent-1',sources={str(p):_hash(p) for p in input},
         case=9254,source_index=SOURCE_ROW,fork_clock=HOME_FROM,roots=[dict(arm=x['arm'],candidate=x['candidate'],
                          event_hash=x['event_sha256'],radius=x['physical']['contact']['radial_m']) for x in r],
         method='Start on two stock SO-101 physically earned answered rim roots, not an unscored seed or alternate body. Shift blade center tangentially toward the actual impact location while preserving signed normal and its change, and actual loaded local velocity of that same offset patch. Differentiate each earlier native rate across the entire actual post-far-separation approach. Solve a bounded linear constrained least-squares step and check the exact forward solution before physically issuing. No stochastic waveform perturbation, contact substep changes, force gain or native ball in a learner.',
         gate='At most three independently earned continuations of each real starting path. A proposed step requires >2mm nominal inward progress, <=3mm axial drift, <=2 degrees signed-face deviation and <=0.18m/s local-patch speed deviation after exact forward propagation. A move that fails physical native legal+ordinary answer, CAD, or at least 1mm actual progress ends the route. Passing skill requires <=58mm signed-face impact, real normal legal and answered, exact native repeat. No other ball/teaching if this gate fails.',
         local_step_m=SIZE,max_stages=3)
    if PLAN.exists():raise FileExistsError('Already sealed')
    _write(PLAN,data)


def geometry(end,location,sign):
    center=end[:3];n=end[3:6]*sign;omega=end[6:9];d=location-center
    vel=end[9:12]+np.cross(omega,d)
    return np.r_[center,n,vel,np.cross(omega,n)]


def values(x,base,radial,axis):
    change=x[:3]-base[:3]
    return dict(inward_m=float(change@radial),axial_drift_m=float(abs(change@axis)),
                face_deg=float(np.rad2deg(np.arccos(np.clip(x[3:6]@base[3:6],-1.,1.)))),
                patch_velocity_change_mps=float(np.linalg.norm(x[6:9]-base[6:9])),
                displacement_m=change.tolist(),new_patch_velocity=x[6:9].tolist())


def plan_step(body,commands,contact,loc):
    nd=round(contact['time_s']/body.m.opt.timestep)-1
    k,last=hard.count(HOME_FROM,nd,body);u=commands[HOME_FROM:HOME_FROM+k,:5].copy();v=u.ravel()
    endpoint=lambda z:body.motion(None,z.reshape(u.shape),last)[1]
    p=endpoint(v); sign=1. if (loc-p[:3])@p[3:6]>0 else -1.
    feat=lambda z:geometry(endpoint(z),loc,sign)
    old=feat(v);n=old[3:6];d=loc-old[:3];d-=n*(d@n); radial=d/np.linalg.norm(d)
    target=np.zeros(len(old));target[:3]=SIZE*radial
    J=np.empty((len(old),len(v)))
    for j in range(len(v)):
        bump=-2.e-5 if v[j]>.7998 else 2.e-5;x=v.copy();x[j]+=bump
        J[:,j]=(feat(x)-old)/bump
    low=np.maximum(-.8-v,-.18);high=np.minimum(.8-v,.18)
    W=TERMINAL_WEIGHTS
    ans=lsq_linear(np.vstack((W[:,None]*J,.23*np.eye(len(v)))),np.r_[W*target,np.zeros(len(v))],
                   bounds=(low,high),tol=1.e-6,max_iter=40)
    variants=[]
    for gain in (1.,.55):
        moved=np.clip(v+gain*ans.x,-.8,.8);x=feat(moved);z=values(x,old,radial,n)
        z.update(gain=gain,rate_rms=float(np.sqrt(np.mean((moved-v)**2))),
                 gate=bool(z['inward_m']>.002 and z['axial_drift_m']<=.003 and z['face_deg']<=2.
                           and z['patch_velocity_change_mps']<=.18))
        variants.append((z,moved))
    eligible=[v for v in variants if v[0]['gate']]
    positive=max(eligible,key=lambda z:z[0]['inward_m']) if eligible else None
    report=dict(contact_clock=nd,direction=radial.tolist(),measured_body_terminal=old.tolist(),
                conditional_options=[r for r,x in variants],weighted_linear_rank=int(np.linalg.matrix_rank(W[:,None]*J)),
                fitted_rms=float(np.sqrt(np.mean(ans.fun**2))))
    if positive is None:return None,report
    new=commands.copy();new[HOME_FROM:HOME_FROM+k,:5]=positive[1].reshape(k,5)
    report['issued']=positive[0]
    return new,report


def run():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['sources'].items()):raise ValueError('Changed sealed source')
    d=_read(SOURCE);c=d['cards'][SOURCE_ROW];r=d['rows'][SOURCE_ROW];o=r['placements']['delivered'][0];start=process_time()
    if c['id']!=9254:raise ValueError('Original release changed')
    result=dict(protocol=_hash(PLAN),branches=[],complete=False)
    with hard.t72.lateral.fixture.school.enabled(cameras=False),hard.MP.centered(d['ready']):
        a=hard.MP.arena(width=64,height=48);cad=hard.MP.arena(width=64,height=48,detail='cad');clear=hard.QUAL.GripClearance(cad.model,stock=True)
        try:
            for w in bases():
                archived=w['physical'];u=np.asarray(archived['commands']);paid=hard.score(a,clear,c,r,o,u)
                if digest_json(paid['events'])!=w['event_sha256'] or not hard.QUAL.received(paid):
                    raise ValueError('Original scored + answered root did not reproduce')
                hard.setup(a,c,r,o)
                for v in u[:HOME_FROM]:a.exchange(v,hard.MP.FAR_COMMAND)
                body=Drive(a)
                arm=dict(arm=w['arm'],root=paid,steps=[],qualified=False)
                result['branches'].append(arm)
                for i in range(p['max_stages']):
                    hit=paid['contact']; loc=np.array(next(e['location'] for e in paid['events'] if e['kind']=='contact' and e['side']==1))
                    z,v=plan_step(body,u,hit,loc)
                    row=dict(stage=i,model=v,native=None)
                    arm['steps'].append(row)
                    if z is None:
                        print('TT191 tangent gated',w['arm'],i,v['conditional_options'],flush=True);break
                    res=hard.score(a,clear,c,r,o,np.vstack((z,[hard.ZERO]*40)));row['native']=res
                    advance=res['contact'] is not None and hit['radial_m']-res['contact']['radial_m']>=.001
                    print('TT191 tangent',w['arm'],i,'paid',res['landed'],res['answered'],
                          'radius',None if not res['contact'] else res['contact']['radial_m'],
                          'CAD',res['clearance']['penetration_samples'],'predicted_inward',v['issued']['inward_m'],flush=True)
                    if not hard.QUAL.received(res) or not advance:break
                    if res['qualified']:
                        repeat=hard.score(a,clear,c,r,o,res['commands'])
                        if digest_json(repeat['events'])!=digest_json(res['events']) or not repeat['qualified']:
                            raise ValueError('Positive teacher path did not independently replay')
                        row['repeat_event_sha256']=digest_json(repeat['events']);arm['qualified']=True;break
                    paid=res;u=np.asarray(res['commands'])
                result['cpu_s']=process_time()-start;_write(OUT,result)
        finally:a.close();cad.close()
    result['complete']=True;result['qualified']=any(r['qualified'] for r in result['branches']);_write(OUT,result)


if __name__=='__main__':
    x=ArgumentParser(description=__doc__);x.add_argument('stage',choices=('seal','run'));globals()[x.parse_args().stage]()

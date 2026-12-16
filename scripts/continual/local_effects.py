"""CL346. Independent steering and drive responses anchored at the current goal."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import offer_capture as source, contact_warning as forecast, phase_drive_probe as probe
from .offer_capture import ROOT,digest,_read,_write
from .phase_drive_probe import actor,motor,access,native,LEVELS,half_table

AXES = ((0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1))
ROLES = ('base','lift','lower','drive','brake','lift_drive','lift_brake','lower_drive','lower_brake')


def controls(arm,shift,aim,ball):
    pose = arm.pose(aim)[0]
    sign = np.sign(pose[4])
    normal = sign*pose[3:]
    jac = arm.tangent(aim)
    direction = sign*jac[3:]
    offset = ball-shift-pose[:3]
    lever = normal@jac[:3]-offset@direction
    up = np.array([0.,0.,1.])-normal[2]*normal
    up /= np.linalg.norm(up)
    # Match the change of normal while keeping the ball near the same face point.
    design = np.vstack([direction/.01,lever/.003,jac[:3]/.03,np.eye(5)/.10])
    tilt = np.linalg.lstsq(design,np.r_[6.*up,np.zeros(9)],rcond=None)[0]
    # Minimum weighted joint speed subject to unit normal drive.
    v = np.linalg.solve(np.eye(5)+25*direction.T@direction,lever)
    drive = .30/60*v/(lever@v+1.e-10)
    return tilt,drive


def requests(player,arm,shift,h,r):
    _,f,aim,rate,clock = forecast.request(player,arm,h,r)
    x,_ = forecast.at_clock(f,clock)
    dq,dv = controls(arm,shift,aim,x)
    return aim,rate,clock,dq,dv


def commands(player,h,goal,axes=AXES):
    q,v,clock,dq,dv = goal
    return np.stack([actor.movement(player,q+i*dq,v+j*dv,clock,h['ref']) for i,j in axes])


def measure(out,face):
    y,ap,m = out['award'],out['approach'],out['pre']
    side = half_table.outcome(y[:,0],out['landing'])
    parts = face.features(ap,m)
    result = []
    for i in range(len(y)):
        r = dict(hit=bool(ap[i,18]==1),side=int(side[i]),stable=bool(y[i].all()))
        if r['hit']:
            departure = out['departure'][i]
            assert departure[1]==1
            n = parts['normal'][i]
            r.update(elevation=float(np.arcsin(n[2])),speed=float(parts['speed'][i]),
                     tick=float(ap[i,0]*60),radial=float(parts['radial'][i]),
                     exit=departure[2:5].tolist(),vertical=float(departure[4]),
                     forward=float(departure[3]),position=departure[5:8].tolist())
        result.append(r)
    return result


def check(p,j,outcome):
    shot = p['placements']['delivered'][j]
    assert outcome['hit']==(shot['near_contact'] is not None),(p['card']['id'],j,outcome)
    paid = [e for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
    side = (1 if paid[j]['location'][0]>=0 else -1) if j<len(paid) else 0
    assert outcome['side']==side and bool(side)==shot['near_landed'],(p['card']['id'],j,side,outcome)


def load_shift():
    with np.load(forecast.optics.gap.DATA) as z:
        return z['shift']


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,body.MODEL,forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (source,forecast,probe,actor,actor.table,actor.table.prior,
        actor.control,actor.servo,actor.flight,motor,motor.cam,motor.path,native,native.source,native.old,
        native.advance,native.advance.a,half_table,access,access.stand,t,t.A,long,body,face))
    cases = list(source.cases(slot,files))
    arm,player,shift = body.Arm(),motor.Motor(False),load_shift()
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,p,cue,j,r,h in cases:
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                g = requests(player,arm,shift,h,r)
                u = commands(player,h,g)
                assert abs(u).max()<=.8
                unique,inv = np.unique(u,axis=0,return_inverse=True)
                with native.source.surface(a,sim,LEVELS['regular']):
                    out = native.branch(t,long,a,sim,hand,s,14,unique)
                values = measure(out,face)
                outcomes = [values[k] for k in inv.ravel()]
                check(p,j,outcomes[0])
                rows.append(dict(id=p['card']['id'],leg=j,sign=r['sign'],clock=r['clock'],
                           u=u.tolist(),outcomes=outcomes,branches=len(values)+2*int(out['award'][:,0].sum())))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

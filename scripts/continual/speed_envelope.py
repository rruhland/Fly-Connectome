"""CL354. Kinematic capacity diagnostic using a learned body model, offline only."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from scipy.optimize import least_squares
from . import posture_access as static,native_access as study,access_witness as prior
from .native_access import center,digest,_read,_write

ROOT = Path('artifacts/cl354_speed_envelope')
ROLES = ('pose','free','travel','drive')


def capacity(q,t,axis,limits,origin,room):
    """Interval of constant joint rates through impact, and excess approach travel."""
    stride,lo,hi = limits[:,:5]
    low,high = -.8*stride,.8*stride
    before = 3 if room else 0
    if room:
        low = np.maximum(low,np.maximum((q-hi)/before,lo-q))
        high = np.minimum(high,np.minimum((q-lo)/before,hi-q))
    excess = np.zeros(5)
    if origin is not None:
        travel = .045*max(0.,t-2.-before)
        if room:
            # q - before * rate must be within travel of origin.
            upper = np.minimum(high,(q-origin+travel)/before)
            lower = np.maximum(low,(q-origin-travel)/before)
            excess = before*np.maximum(0.,lower-upper)
            low,high = np.minimum(high,lower),np.maximum(low,upper)
        else:
            excess = np.maximum(0.,abs(q-origin)-travel)
    fastest = np.where(axis>0,high,low)
    return 60*(axis@fastest),fastest,excess


def check(z,arm,shift,limits,f,side,face,origin,role,detail=False):
    q,t = z[:5],z[5]
    point,vin = static.warning.at_clock(f,t)
    vout = static.policy.flight.goal(point,side,'gravity')
    wish = (vout-vin)/np.linalg.norm(vout-vin)
    pose = arm.pose(q)[0]
    x,n = pose[:3]+shift,face*pose[3:]
    gap = point-x
    axial = gap@n-.026
    tangent = gap-(gap@n)*n
    sink = static.sink(x,n)
    jac = arm.tangent(q)
    axis = n@jac[:3]-gap@(face*jac[3:])
    need = (vout+.935*vin)@wish/1.935
    reach = origin if role in ('drive','travel') else None
    speed,v,excess = capacity(q,t,axis,limits,reach,role in ('drive','free'))
    missing = max(0.,need-speed) if role!='pose' else 0.
    residual = np.r_[axial/.005,tangent/.035,(n-wish)/.06,excess/.01,sink/.002,missing/.085]
    if not detail:
        return residual
    angle = np.degrees(np.arccos(np.clip(n@wish,-1.,1.)))
    ok = (abs(axial)<=.010 and np.linalg.norm(tangent)<=.060 and angle<=7
          and excess.max()<=.02 and sink<=.003 and missing<=.15)
    return dict(cost=float(residual@residual),ok=bool(ok),angle=float(angle),offset=float(np.linalg.norm(tangent)),
            excess=float(excess.max()),depth=float(point[1]),axial=float(axial),q=q.tolist(),clock=float(t),
            side=side,face=face,sink=float(sink),need=float(need),speed=float(speed),v=v.tolist())


def solve(player,sample,r,h):
    arm,shift,limits = player.arm,player.shift,player.bank.limits
    f = np.asarray(r['y'])
    origin = np.array(h['q'][:5])
    starts = static.fit(arm,shift,limits,sample,f,dict(actual=origin,ready=origin,free=None))
    t0,t1 = 60*static.motor.path.project(f,np.array([-1.38,-1.9]))[2]
    bounds = np.r_[limits[1,:5],t0],np.r_[limits[2,:5],t1]
    pool = []
    for which in ('actual','free'):
        for p in starts[which]:
            z = np.r_[p['pose'],p['clock']]
            args = arm,shift,limits,f,p['side'],p['face'],origin
            pool.append((z,args))
            role = 'drive' if which=='actual' else 'free'
            outcome = check(z,*args,role,True)
            if not outcome['ok']:
                opt = least_squares(check,z,args=(*args,role),bounds=bounds,max_nfev=35,ftol=1.e-5)
                pool.append((opt.x,args))
    # Every screen sees exactly the same poses, including optimized drives.
    results = {}
    for role in ROLES:
        fits = [check(z,*args,role,True) for z,args in pool]
        results[role] = min(fits,key=lambda k:(not k['ok'],k['cost']))
    return results


def run(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    path = study.ROOT/f'case-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),path,body.MODEL,study.game.motor.BANK,static.optics.gap.DATA}
    files.update(Path(k.__file__) for k in (body,static,static.motor,static.motor.path,static.warning,
        static.policy,static.policy.flight,study,prior,center,center.motor.job))
    player = center.Player(body.Arm(),False)
    sample = static.cloud(player.arm,player.shift,player.bank.limits)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = []
    for r,(_,h,meta) in zip(data['rows'],study.examples(slot,files),strict=True):
        assert all(r[k]==v for k,v in meta.items())
        out = solve(player,sample,r,h)
        rows.append(dict(**meta,stable=all(prior.best(r)['award']),fits=out))
        print(slot,r['launch'],*[int(out[k]['ok']) for k in ROLES],flush=True)
    _write(ROOT/f'case-{slot}.json',dict(cpu=process_time()-start,rows=rows,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

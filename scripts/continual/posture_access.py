"""CL337. Diagnostic contact sets, isolated from all deployed controllers."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc
from scipy.optimize import least_squares
from . import contact_warning as warning
from .contact_warning import policy,motor,optics,digest,_read,_write

ROOT = Path('artifacts/cl337_posture_access')
STARTS = ('actual','ready','free')


def target(f,t,side):
    point,v = warning.at_clock(f,t)
    change = policy.flight.goal(point,side,'gravity')-v
    return point,change/np.linalg.norm(change)


def sink(x,n):
    # Lowest point of the disk in the table halfspace y >= -1.37.
    radius = warning.RADIUS
    yy = np.sqrt(max(0.,1.-n[1]**2))
    zz = np.sqrt(max(0.,1.-n[2]**2))
    d = -1.37-x[1]
    if d>radius*yy:
        return 0.
    low = -radius*zz
    if radius*n[1]*n[2]/max(zz,1.e-10)<d:
        w = d/max(yy,1.e-10)
        low = (-w*n[1]*n[2]-abs(n[0])*np.sqrt(max(0.,radius**2-w*w)))/max(yy,1.e-10)
    return max(0.,.76-(x[2]+low))


def residual(y,arm,shift,f,side,face,origin,summary=False):
    q,t = y[:5],y[5]
    point,wish = target(f,t,side)
    pose = arm.pose(q)[0]
    x,n = pose[:3]+shift,face*pose[3:]
    offset = point-x
    axial = offset@n
    tangent = offset-axial*n
    blocked = np.zeros(5) if origin is None else np.maximum(0.,np.abs(q-origin)-.045*(t-2))
    penetration = sink(x,n)
    cost = np.r_[(axial-.026)/.005,tangent/.035,(n-wish)/.06,blocked/.01,penetration/.002]
    if not summary:
        return cost
    angle = np.degrees(np.arccos(np.clip(n@wish,-1.,1.)))
    ok = (abs(axial-.026)<=.010 and np.linalg.norm(tangent)<=.060 and angle<=7
          and blocked.max()<=.02 and penetration<=.003)
    return dict(cost=float(cost@cost),ok=bool(ok),angle=float(angle),offset=float(np.linalg.norm(tangent)),
                excess=float(blocked.max()),depth=float(point[1]),axial=float(axial-.026),
                pose=q.tolist(),clock=float(t),side=side,face=face,sink=float(penetration))


def cloud(arm,shift,limits):
    lower,upper = limits[1:,:5]
    joints = qmc.scale(qmc.Sobol(5,scramble=True,seed=337).random_base2(15),lower,upper)
    p = arm.pose(joints)
    return joints,p[:,:3]+shift,p[:,3:]


def fit(arm,shift,limits,sample,f,origins):
    q,x,n = sample
    low,high = limits[1:,:5]
    t0,t1 = 60*motor.path.project(f,np.array([-1.38,-1.9]))[2]
    candidates = {k:[] for k in STARTS}
    for side in (-1,1):
        for face in (-1,1):
            seeds = {k:(np.inf,None) for k in STARTS}
            for t in np.linspace(t0,t1,9):
                point,wish = target(f,t,side)
                delta = point-x
                along = (delta*n).sum(1)*face
                err = ((along-.026)/.032)**2+np.sum(delta**2,axis=1)/.07**2+np.sum((n*face-wish)**2,axis=1)/.18**2
                for k,origin in origins.items():
                    z = err if origin is None else err+np.sum(np.maximum(0.,np.abs(q-origin)-.045*(t-2))**2,axis=1)/.12**2
                    j = int(np.argmin(z))
                    if z[j]<seeds[k][0]:
                        seeds[k] = z[j],np.r_[q[j],t]
            for k,(_,seed) in seeds.items():
                args = arm,shift,f,side,face,origins[k]
                opt = least_squares(residual,seed,args=args,bounds=(np.r_[low,t0],np.r_[high,t1]),
                                    max_nfev=60,ftol=1.e-6)
                candidates[k].append(residual(opt.x,*args,summary=True))
    return {k:sorted(g,key=lambda r:(not r['ok'],r['cost'])) for k,g in candidates.items()}


def run(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK,optics.gap.DATA}
    files.update(Path(o.__file__) for o in (body,motor,motor.path,policy,policy.flight,warning))
    actor,arm = motor.Motor(False),body.Arm()
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    sample = cloud(arm,shift,actor.limits)
    rows = []
    later = [row for row in warning.histories(files) if row[1]]
    for group,leg,p,r in later[slot::4]:
        _,x,q,ref = p['obs'][r['tick']]
        h = dict(x=x,q=q,ref=ref)
        f = warning.request(actor,arm,h,r)[1]
        origins = dict(actual=np.array(q),ready=np.array(p['obs'][0][2]),free=None)
        solutions = fit(arm,shift,actor.limits,sample,f,origins)
        placed = p['placements']['delivered'][leg]
        rows.append(dict(id=p['card']['id'],group=group,leg=leg,hit=placed['near_contact'] is not None,
                   legal=placed['near_landed'],solutions=solutions))
    _write(ROOT/f'case-{slot}.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

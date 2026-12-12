"""Estimate face geometry and speed access on the 49 historical deep arrivals."""
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from . import tt1065_rotary_transfer as body
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2190_speed_envelope')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'poses.npz'
FLIGHT = ROOT.parent/'tt2130_deep_observations/forecasts.npz'
MOTOR = ROOT.parent/'tt2131_response_window/pulses.npz'
LIMIT = ROOT.parent/'tt1822_low_swing/trials-0.npz'
SPEED = np.deg2rad(60)/.192
SEED = 21901212


def design():
    ROOT.mkdir()
    files = [FLIGHT,MOTOR,LIMIT,body.MODEL,Path(body.__file__),Path(__file__),
             ROOT.parent/'tt2161_face_audit/summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=SEED,method='Sample 2^18 postures near the conventional low limits '
        'and 2^18 more across the joint box. Choose roll analytically for '
        'a high drive with small variations. Use privileged no-arm TT2130 '
        'flight at y=-1.53 with local constant gravity, TT1065 body, and '
        'TT2162 approximate face departure at 0.05 m/s spacing. Estimate '
        'flight to the far table with a margin. Check onset and tick-six '
        'travel from measured joints at no-load speed. Compare uniform '
        '2 m/s normal speed cap with plausible joint speeds constrained '
        'by proximity to the lower stop. This is a diagnostic screen only. '
        'Pose, speed, acceleration, timing, clearance and trajectory may '
        'not be jointly realizable. The first 12 informed this design.'))


def dot(a,b):
    return (a*b).sum(-1)


def norm(a):
    return np.sqrt(dot(a,a))


def ray(y,sec):
    x = np.array([y[0],-1.53,y[1]])
    return (x+sec[:,None]*y[3:6]-.5*(sec**2)[:,None]*[0,0,9.81],
            y[3:6]-sec[:,None]*[0,0,9.81])


def sample(arm,lo,hi):
    z = qmc.Sobol(5,seed=SEED).random_base2(19)
    q = lo+z*(hi-lo)
    sl = slice(0,len(z)//2)
    q[sl,0] = (z[sl,0]*2-1)*1.46
    q[sl,1:3] = lo[1:3]+np.maximum(z[sl,1:3]-.18,0)**2*.7
    q[sl,3] = z[sl,3]*.89+.76
    b = body.basis(q,*arm.sign)
    return q,b[:,:,:11]@arm.coef[:11,0],b[:,:,3],b[:,:,10],z[:,4],np.arange(len(q))>=len(q)//2


def screen(y,bank,arm,limits,trace):
    stride,lo,hi = limits[:,:5]
    q,c,lat,vert,z,wide = bank
    t = (c[:,1]+1.57)/y[4]
    x,v = ray(y,t)
    s = (abs(x[:,0]-c[:,0])<.19)&(abs(x[:,2]-c[:,2])<.19)
    q,c,lat,vert,t,z,wide = [u[s] for u in (q,c,lat,vert,t,z,wide)]
    x,v = ray(y,t)
    aim = np.c_[-x[:,0],np.full(len(v),2.35),np.full(len(v),4.90)]-v-[0.,.25,-.27]
    rot = np.arctan2(dot(aim,vert),dot(aim,lat))-np.arctan2(*arm.coef[-2:,1][::-1])+.18*(z-.5)
    rolls = rot[:,None]+np.pi*np.arange(-2,4)
    distance = np.where((rolls>=lo[4])&(rolls<=hi[4]),abs(rolls-trace[0,10]),np.inf)
    q[:,4] = rolls[np.arange(len(q)),np.argmin(distance,1)]
    assert np.all((q>=lo)&(q<=hi))
    p = arm.pose(q)
    c,n = p[:,:3],p[:,3:]
    n *= np.sign(n[:,1:2])
    for _ in range(5):
        x,v = ray(y,t)
        t = np.clip(t+(.026-dot(x-c,n))/np.minimum(-.4,dot(v,n)),-.145,.14)
    x,v = ray(y,t)
    gap = norm(x-c-n*.026)
    ok = ((gap<=.076)&(dot(v,n)<-.45)&(abs(dot(x-c,n)-.026)<1.e-5)&(x[:,2]>=.78)
          &(x[:,1]>-1.82)&(x[:,1]<-.85))
    x,v,c,n,q,t,gap,wide = [r[ok] for r in (x,v,c,n,q,t,gap,wide)]
    # The derivative of the signed plane gap includes both rigid motions.
    lever = np.zeros((len(t),5))
    for j in range(5):
        p = q.copy()
        p[:,j] += .00001
        h = arm.pose(p)
        nn = h[:,3:]*np.sign(h[:,4:5])
        lever[:,j] = (dot(x-c,n)-dot(x-h[:,:3],nn))/.00001
    k = dot(v,n)
    speed = np.full(len(t),np.inf)
    for step in range(5,67):
        e = step*.05
        o = v+(1.935*(e-k))[:,None]*n+[0,.25,-.27]
        u = (o[:,2]+np.sqrt(o[:,2]**2+19.62*(x[:,2]-.78)))/9.81
        landing = x[:,:2]+o[:,:2]*(u/(1+.09*u*norm(o)))[:,None]
        net_time = -x[:,1]/np.maximum(.01,o[:,1]-.10)
        valid = ((landing[:,1]>.12)&(landing[:,1]<1.23)&(abs(landing[:,0])<.64)&
                 (x[:,2]+net_time*(o[:,2]-4.905*net_time)>.96))
        speed = np.minimum(speed,np.where(valid,e,np.inf))
    ticks = y[2]+60*t
    def travel(j):
        return np.max(abs(q-trace[j,6:11]),axis=1)<=SPEED*(ticks-j)/60
    early,late = travel(0),travel(6)
    # A two-control ramp from rest cannot deliver full upward joint speed
    # at zero excursion. This is a heuristic, not a hard dynamic bound.
    limit = np.array([4.,2.,2.,4.,4.])
    available = np.minimum(limit,60*np.where(lever>0,q-lo,hi-q))
    ceiling = dot(abs(lever),available)
    fast = dot(abs(lever),np.broadcast_to(limit,lever.shape))
    results = {}
    seeds = []
    for r in (.050,.065,.076):
        interior = (gap<=r)&np.isfinite(speed)
        for name,mask in [('geometry',True),('outside',wide&((q[:,1]>-.99)|(q[:,2]>-.95)|(q[:,3]<.2))),
                          ('early',early),('late',late),('speed',early&(speed<=2.)),
                          ('drive',early&(speed<=fast)),('ramp',early&(speed<=ceiling)),
                          ('delayed',late&(speed<=ceiling))]:
            results[f'{int(r*1000)}_{name}'] = int(np.sum(interior&mask))
        loss = speed+np.maximum(0,speed-ceiling)+4*gap
        idx = np.flatnonzero(interior&early)
        if len(idx):
            j = idx[loss[idx].argmin()]
            seeds.append(np.r_[q[j],ticks[j],gap[j],speed[j],ceiling[j],lever[j]])
        else:
            seeds.append(np.full(14,np.nan))
    return results,np.stack(seeds)


def run():
    design()
    arm = body.Arm()
    with np.load(FLIGHT) as f,np.load(MOTOR) as g,np.load(LIMIT) as h:
        y,trace,limits = f['labels'],g['trace'],h['limits']
    bank = sample(arm,*limits[1:,:5])
    rows,seeds = zip(*(screen(v,bank,arm,limits,t) for v,t in zip(y,trace,strict=True)))
    np.savez_compressed(DATA,seeds=seeds,keys=list(rows[0]),counts=[list(r.values()) for r in rows])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'])


def report():
    with np.load(DATA) as d:
        counts,keys,seeds = d['counts'],d['keys'],d['seeds']
    assert counts.shape==(49,24)
    for j,r in enumerate((50,65,76)):
        np.testing.assert_array_equal(np.isfinite(seeds[:,j,0]),counts[:,j*8+2]>0)
        assert np.nanmax(seeds[:,j,6])<=r*.001
    stats = {k:dict(zip(keys.tolist(),(counts[sl]>0).sum(0).tolist(),strict=True))
        for k,sl in [('train',slice(31)),('fourth',slice(31,43)),('varied',slice(43,49))]}
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats)


if __name__=='__main__':
    run()

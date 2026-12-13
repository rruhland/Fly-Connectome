"""Screen the latest potential face intersections on the native no-arm path."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.spatial import cKDTree
from . import tt2241_drive_audit as J, tt2217_bounce_precision as B, tt2190_speed_envelope as S
from .tt4_transfer_trial import _read,_write,_hash

D = J.D
ROOT = Path('artifacts/tt2242_late_window')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'late.npz'
FIELDS = ['geometry','distance','drive','ramp','free']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(J.__file__),Path(B.__file__),Path(S.__file__),Path(S.body.__file__),
             J.ROOT/'summary.json',B.DATA,B.PLAN,S.PLAN,S.LIMIT,S.body.MODEL,S.MOTOR]
    _write(PLAN,dict(pins=D.W.T.G.B.A.pins(files),fields=FIELDS,
        method='Earlier 31 only. Reproduce no-arm native paths before depth '
        '1.82. Test TT2190 joint samples with analytic roll. For each time, '
        'require center offset <=65 mm on front face and plane crossing '
        'between adjacent collision samples with a static blade. Add '
        'no-load travel, approximate legal departure with normal speed '
        '<=2.1 m/s, lever-speed screen from TT2190 and then shoulder and '
        'elbow at least .04 rad off their lower stops. Record last times. '
        'These are estimates ignoring clearance, inertia, coupling and '
        'motion into the ball. No trajectory or legal award claims.',
        gate='Pursue later launches if at least ten arms have a ramp '
        'candidate two or more ticks after their nominal TT2162 contact.'))


def positions(path,bank,tree,arm,trace,limits):
    stride,lo,hi = limits[:,:5]
    pose,centers,lat,vert,z,_ = bank
    parts = []
    for k in range(1,len(path)):
        t,x,v = path[k,0],path[k,1:4],path[k,4:7]
        sel = tree.query_ball_point(x,.081)
        if not sel:
            continue
        idx = np.asarray(sel)
        q = pose[idx].copy()
        aim = np.array([-x[0],2.35,4.90])-v-[0.,.25,-.27]
        rot = np.arctan2(vert[idx]@aim,lat[idx]@aim)-np.arctan2(*arm.coef[-2:,1][::-1])+.18*(z[idx]-.5)
        rolls = rot[:,None]+np.pi*np.arange(-2,4)
        cost = np.where((rolls>=lo[4])&(rolls<=hi[4]),abs(rolls-trace[0,10]),np.inf)
        q[:,4] = rolls[np.arange(len(q)),np.argmin(cost,axis=1)]
        p = arm.pose(q)
        c,n = p[:,:3],p[:,3:]
        n *= np.sign(n[:,1:2])
        now = S.dot(n,x-c)
        before = S.dot(n,path[k-1,1:4]-c)
        cross = (now<=.026)&(before>.026)&(n@v<-.45)
        if not cross.any():
            continue
        q,c,n,now,before = [a[cross] for a in (q,c,n,now,before)]
        frac = (.026-now)/(before-now)
        states = path[k]+frac[:,None]*(path[k-1]-path[k])
        gap = S.norm(states[:,1:4]-c-.026*n)
        mask = gap<=.065
        if mask.any():
            parts.append(np.column_stack([states[mask,:7],q[mask],c[mask],n[mask],gap[mask]]))
    return np.vstack(parts)


def screen(rows,trace,limits,arm):
    ticks = rows[:,0]*60
    x,v,q,c,n = [rows[:,a:b] for a,b in [(1,4),(4,7),(7,12),(12,15),(15,18)]]
    _,lo,hi = limits[:,:5]
    assert np.all((lo<=q)&(q<=hi))
    lever = np.empty_like(q)
    for k in range(5):
        h = arm.pose(q+np.eye(5)[k]*1.e-5)
        direction = h[:,3:]*np.sign(h[:,4:5])
        lever[:,k] = (.026-S.dot(x-h[:,:3],direction))*1.e5
    cap = S.dot(abs(lever),np.minimum([4.,2.,2.,4.,4.],60*np.where(lever>0,q-lo,hi-q)))
    travel = np.max(abs(q-trace[0,6:11]),axis=1)<=S.SPEED*ticks/60
    need = np.full(len(rows),np.inf)
    for speed in np.arange(5,43)*.05:
        o = v+(1.935*(speed-S.dot(v,n)))[:,None]*n+[0.,.25,-.27]
        dt = (o[:,2]+np.sqrt(o[:,2]**2+19.62*(x[:,2]-.78)))/9.81
        land = x[:,:2]+o[:,:2]*(dt/(1+.09*dt*S.norm(o)))[:,None]
        net = -x[:,1]/np.maximum(.01,o[:,1]-.10)
        ok = ((land[:,1]>.12)&(land[:,1]<1.23)&(abs(land[:,0])<.64)&
              (x[:,2]+net*(o[:,2]-4.905*net)>.96))
        need[ok] = np.minimum(need[ok],speed)
    drive = travel&np.isfinite(need)
    ramp = drive&(need<=cap)
    free = ramp&np.all(q[:,1:3]>=lo[1:3]+.04,axis=1)
    data = np.column_stack([rows,need,cap])
    return np.stack([data[np.argmax(np.where(mask,ticks,-1))] if mask.any() else np.full(data.shape[1],np.nan)
                     for mask in (np.ones(len(rows),bool),travel,drive,ramp,free)])


def run():
    design()
    a,m,_ = D.L.setup(0)
    flight = B.H.native.NativeBallFlight(a)
    arm = S.body.Arm()
    with np.load(B.DATA) as f,np.load(S.MOTOR) as g:
        states,trace = f['s'][:D.N],g['trace'][:D.N]
    bank = S.sample(arm,*m.limits[1:,:5])
    tree = cKDTree(bank[1])
    results = []
    for i,state in enumerate(states):
        path = flight.path(*state.reshape(3,3),1,bounced=False,horizon=.65)
        path = path[path[:,2]>=-1.82]
        rows = positions(path,bank,tree,arm,trace[i],m.limits)
        best = screen(rows,trace[i],m.limits,arm)
        results.append(best)
        print(i,len(rows),np.round(best[:,0]*60,2),flush=True)
    np.savez_compressed(DATA,results=results)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['passed'])


def report():
    old = D.F.load()
    with np.load(DATA) as f:
        results = f['results']
    nominal = old['approach'][:D.N,96]
    stats = {}
    for k,key in enumerate(FIELDS):
        r = results[:,k]
        valid = np.isfinite(r[:,0])
        paired = valid&(nominal[:,18]>0)
        diff = (r[paired,0]-nominal[paired,0])*60
        stats[key] = dict(n=int(valid.sum()),paired=int(paired.sum()),gain=D.B.describe(diff),
                          later=int((diff>=2).sum()),depth=D.B.describe(-r[valid,2]))
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats,passed=stats['ramp']['later']>=10)


if __name__=='__main__':
    run()

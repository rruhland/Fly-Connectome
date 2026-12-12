"""Keep one motor command inside a changing envelope of successful consequences."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt879_margin_calibration as A, tt835_net_response as N
from .tt4_transfer_trial import _read,_write,_hash

D,H,R,L = A.D,A.H,N.R,N.R.L
ROOT = Path('artifacts/tt880_adaptive_envelope')
PLAN = ROOT/'protocol.json'
ROLES = ('original','fixed','wins','carry','reverse')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (A,D,H,N,R,L,L.U.E,N.W,N.W.L)]
    files += [Path(__file__),A.PLAN,A.ROOT/'summary.json',A.ROOT/'rows.json.gz',L.U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,
        method='TT879 directions agreed on all 11 ordinary TT865 failures '
        'before 30 but no probability trigger passed. Test a continuous '
        'joint response in nominal training only. Move inside an envelope '
        'over three predicted consequences of the +10 drive. Start one '
        'normalized unit inside each border. On old legal awards track '
        'each marginal 95th percentile by stochastic approximation. On '
        'failure shrink the least safe dimension by .10 normalized units. '
        'Limit width to [.25,3] units. Use TT848 and TT850 then update on '
        'each historical TT865 award after prediction. Compare fixed, '
        'successes only and reverse. No altered shot feedback, no thresholds '
        'on TT879 risk scores, no assumption that future arrivals stay fixed '
        'in live play. Check union of changed ordinary decisions before 30.',
        gate='Nominal original must match >=90% of real awards on the union '
        'and reproduce half or more of actual early ordinary faults. For '
        'carry require >=5 net saves, <=2 losses, no paid opening loss, '
        'better than fixed, wins and reverse and at least four true failures '
        'recovered. Stop before native if any condition fails.'))


class Band:
    def __init__(self):
        self.bound = -np.ones(3)

    def update(self,v,y):
        if y:
            self.bound += .1*((v>self.bound).astype(float)-.05)
        else:
            self.bound[np.argmax(v)] -= .1
        self.bound = np.clip(self.bound,-3.,-.25)


def response(m,x,body,d,v,bound):
    excess = np.maximum(v-bound,0.)
    if not excess.any():
        return np.zeros_like(d)
    t,path,_,_ = N.W.feature(m,x,*body,d)
    poses = m.mapper.predict(path)
    z = H.B.H.C.strike(np.array(x)[None],poses[None])[0]
    j = int(np.clip(np.ceil(t),1,10))
    def jac(i):
        u = np.eye(5)*.001
        y = m.mapper.predict(np.vstack([path[i]+u,path[i]-u]))
        mat = (y[:5]-y[5:]).T/.002@m.impulse[i]
        mat[3:] *= np.sign(poses[i,4])
        return mat
    a,b = jac(j-1),jac(j)
    pose = a+(t-j+1)*(b-a)
    radial,depart,dt = R.effect(z,pose,60.*(b-a))
    _,vy,vz = z[18:21]
    y = x[1]+x[4]*z[0]
    height = x[2]+x[5]*z[0]-4.905*z[0]**2
    dh = (x[5]-9.81*z[0])*dt
    speed = np.sqrt(max(.04,vz*vz+19.62*(height-.78)))
    duration = (vz+speed)/9.81
    duration_change = (duration*depart[2]+dh)/speed
    depth = x[4]*dt+(duration*depart[1]+vy*duration_change)/(1.+.055*max(0.,vy*duration))**2
    net_time = -y*(1.-.055*y)/max(vy,1.)
    delta = (-(1.-.11*y)*x[4]*dt-net_time*depart[1])/max(vy,1.)
    lift = dh+net_time*depart[2]+(vz-9.81*net_time)*delta
    base = H.B.estimate(x,z)[0]
    up = max(0.,.9325-.12*bound[1]-H.forecast(x,z))
    length = np.clip(base,-.20*bound[1],1.37+.20*bound[2])-base
    mat = np.vstack([radial,.14*lift,.045*depth,.02*depart,1.2*dt,.08*pose[3:],.3*pose[:3]])
    target = np.r_[-min(.04,.01*excess[0]),.14*min(up,.15),.045*np.clip(length,-.45,.45),np.zeros(len(mat)-3)]
    return N.W.L.bounded(mat,target).reshape(10,5)


def stream():
    p = _read(A.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = _read(A.ROOT/'rows.json.gz')
    assert _hash(A.ROOT/'rows.json.gz')==_read(A.ROOT/'summary.json')['rows']
    m = D.X.M.Motor()
    bands = [Band() for _ in range(3)]
    prev = None
    src = _read(D.PLAN)
    for r in rows:
        i,j,k = r['game'],r['j'],r['k']
        v = np.array(r['margins'])
        limits = np.stack([b.bound for b in bands])
        if i>=0 and r['position']<30 and np.any(v>limits):
            if i!=prev:
                g = _read(Path(p['files'][p['n']+i]))
                g = g['physical'] or _read(Path(src['groups'][i//8][D.INDICES[i%8]]))
                prev = i
            pt = g['points'][j]
            w = pt['windows'][k]
            e = pt['credit'][k]['eligibility']
            assert A.predict(m,w,e)[1]==r['margins']
            h = w['pre']+w['ticks'][:11]
            a,b = h[-2:]
            x,body = b['x'],(b['q'],a['q'],b['ref'])
            d,_ = m.readout(D.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
            u = [response(m,x,body,d,v,l) for l in limits]
            info = dict(panel=i//8,i=i,j=j,k=k,first=r['position']==0,paid=r['legal'],
                        lateral=bool(i%2),limits=limits.tolist(),cause=r['cause'],margins=v.tolist())
            yield info,(h,np.stack([d,d+u[0],d+u[1],d+u[2],d-u[2]]))
        if r['legal']:
            bands[1].update(v,True)
        bands[2].update(v,r['legal'])


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    jobs = list(stream())
    print(len(jobs),flush=True)
    L.U.E.F.compiled()
    L.U.init()
    rows = [dict(r,grades=L.grade(job)[0]) for r,job in jobs]
    s = R.stats(rows)
    real = np.array([r['paid'] for r in rows])
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    missed = ~real&~y[:,0]
    rescued = int((missed&y[:,3]).sum())
    ok = (s['agree']>=.9*s['n'] and missed.sum()>=6 and s['legal'][3]>=s['legal'][0]+5 and
          s['lost'][3]<=2 and not s['opening'][3] and rescued>=4 and
          s['legal'][3]>max(s['legal'][i] for i in (1,2,4)))
    print(s,missed.sum(),rescued,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,cpu=process_time()-t,
        reproduced=int(missed.sum()),rescued=rescued,advance=bool(ok)))


if __name__=='__main__':
    globals()[sys.argv[1]]()

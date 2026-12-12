"""Can earlier joint commands recover a future extreme miss?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import lsq_linear
from . import tt806_intercept_games as D
from .tt4_transfer_trial import _read,_write,_hash

R,E,C = D.N.R,D.E,D.C
A,H = E.A,E.H
ROOT = Path('artifacts/tt809_early_intercept')
PLAN = ROOT/'protocol.json'
ROLES = ('ordinary','intercept','prepare','whole','reverse')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (D,R,E,C,D.N,A,A.U.R,H,H.C)]
    files += [Path(__file__),R.T.ROOT/'rows.json.gz',E.PLAN,D.PLAN,A.U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Astra observed no TT788 successes above 84 mm final anticipated radius. '
        'Earlier threshold 85 mm chosen after inspection. TT788 historical ordinary '
        'shots above it at +6. Extend TT803 coupled impulse to 14 commands. Issue '
        'first four increments then finish as TT806 on actual attained body, or '
        'carry remaining ten increments as well. Reverse case negates the full '
        'change. Archived optical packets and nominal body propagation for all roles. '
        'Bound headroom using later extreme labels. No live action selection or qualification.',
        gate='Advance only if at least four distinct first-30 native losses on approaches '
        'with +10 radius >=84 mm also fail both baselines in rehearsal and are fixed '
        'by one shared new movement. Require >=2 lateral among them, better than '
        'reverse and original agreement >=80%. Prefer most fixed, then fewest losses. '
        'Report blanket action costs. No training a trigger without authority.'))


def preview(m,x,q,prev,ref):
    d = m.policy.read(6,x)[0]
    _,t,path = E.predict(m,x,q,prev,ref,d[6:])
    y = np.array(x)
    dt = 4./60.
    y[:3] += y[3:]*dt
    y[2] -= 4.905*dt**2
    y[5] -= 9.81*dt
    pose = m.mapper.predict(path[4:])
    z = H.C.strike(y[None],pose[None])
    return t,path,z[0],H.V.G.tangent(z)[0],y


def correction(m,op,t,path,z,off,y):
    j = int(np.clip(np.ceil(t),5,14))
    def jac(i):
        u = .001*np.eye(5)
        pts = m.mapper.predict(np.vstack([path[i],path[i]+u,path[i]-u]))
        mat = (pts[1:6]-pts[6:]).T/.002@op[i]
        mat[3:] *= np.sign(pts[0,4])
        return mat
    a,b = jac(j-1),jac(j)
    position = (j-t)*a+(t-j+1)*b
    radial,depart,lag = R.effect(z,position,60.*(b-a))
    mat = np.vstack([radial,.030*depart,1.5*lag,.08*position[3:],.15*position[:3]])
    _,vy,vz = z[18:21]
    depth = vy*(vz+np.sqrt(max(0.,vz**2+19.62*(y[2]-.77))))/9.81
    speed = np.clip(.85*(2.65-depth),-.45,.65)
    target = np.r_[max(-.040,.05-np.linalg.norm(off)),0.,.03*speed,.015*speed,np.zeros(7)]
    sol = lsq_linear(np.vstack([mat,.003*np.eye(70)]),np.r_[target,np.zeros(70)],
                     bounds=(-.4,.4),method='bvls')
    assert sol.success
    return sol.x.reshape(14,5)


def grade(m,w,tape,delta):
    h = w['pre']+w['ticks'][:11]
    d = A.drive(m,h)
    def body(sign):
        def action(j,x,q,prev,ref):
            if j<6:
                return np.array(tape[j])
            return m.actor.act('optical',d[j]+sign*delta[j-6],q,prev,ref,m.limits)
        return A.U.R.prepare(A.U.T.grader,h,m.limits,action)
    def finish(model,b):
        return model.readout(m,C.Memory('carry'),h[-1]['x'],*b,d[10:])[0]
    def test(b,variants):
        return A.U.E.grade(A.U.T.grader,np.stack(variants),m.actor.gain,*b,m.limits[0])
    b = body(0)
    ref = test(b,[finish(E.M.Motor,b),finish(D.Motor,b)])
    b = body(1)
    a = finish(D.Motor,b)
    direct = test(b,[a,a+delta[4:]])
    b = body(-1)
    rev = test(b,[finish(D.Motor,b)-delta[4:]])
    return np.vstack([ref,direct,rev]).tolist()


def collect():
    m = D.Motor()
    op = E.impulse(m)
    prior = iter(_read(R.T.ROOT/'rows.json.gz'))
    for name in E.PANELS:
        for i in range(24):
            _,g = E.game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if c['eligibility'].get('slow'):
                        continue
                    old = next(prior)
                    assert (name,i,j,k)==tuple(old[v] for v in ('panel','i','j','k'))
                    a,b = w['ticks'][5:7]
                    args = preview(m,b['x'],b['q'],a['q'],b['ref'])
                    early = float(1000*np.linalg.norm(args[3]))
                    if early<85.:
                        continue
                    delta = correction(m,op,*args)
                    y = grade(m,w,p['actions'][w['t']:w['t']+6],delta)
                    yield dict(panel=name,i=i,j=j,k=k,early=early,late=float(np.linalg.norm(old['pred'][0])),
                        grades=y,paid=c['legal'],lateral=p['card']['exposure']=='lateral',
                        count=p['opening_count']+k)
    assert next(prior,None) is None


def stats(rows):
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    paid = np.array([r['paid'] for r in rows])
    eligible = np.array([r['late']>=84 and r['count']<30 for r in rows])&~paid&~y[:,:2].any(1)
    lat = np.array([r['lateral'] for r in rows])
    paired = y&eligible[:,None]
    return dict(n=len(y),agree=int(sum(y[:,0]==paid)),legal=y.sum(0).tolist(),
        lost=(y[:,1:2]&~y).sum(0).tolist(),gain=(~y[:,1:2]&y).sum(0).tolist(),
        extreme=int(sum(eligible)),fixed=paired.sum(0).tolist(),lateral=paired[lat].sum(0).tolist())


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    A.U.E.F.compiled()
    A.U.init()
    start = process_time()
    rows = list(collect())
    s = stats(rows)
    passed = [i for i in (2,3) if s['agree']>=.80*s['n'] and s['fixed'][i]>=4 and
              s['fixed'][i]>s['fixed'][4] and s['lateral'][i]>=2]
    best = max(passed,key=lambda i:(s['fixed'][i],-s['lost'][i])) if passed else None
    print(s,best)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,pooled=s,rows=rows,
                                   best=best,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()

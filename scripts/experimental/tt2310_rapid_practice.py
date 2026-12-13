"""Practice on one rapid roster, test transfer to the next two without search."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2303_rapid_cuts as X
from .tt4_transfer_trial import _read,_write,_hash

H,D = X.H,X.D
R,P,B,T,A = H.R,H.P,H.B,H.T,H.T.A
L,C,W = P.L,R.C,P.W
ROOT = Path('artifacts/tt2310_rapid_practice')
PLAN = ROOT/'protocol.json'
SEED = 23101213
N = 14
ROLES = ('carry','start','zero')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    X.verify()
    files = [Path(__file__),Path(X.__file__),X.PLAN,X.DATA,X.ROOT/'summary.json',H.ROOT/'summary.json',
             P.B.PLAN,P.B.DATA,P.B.RESULT,P.B.ROOT/'summary.json',P.F.BANK,Path(P.T.C.F.B.__file__)]
    _write(PLAN,dict(pins={**_read(T.PLAN)['pins'],**W.T.G.B.A.pins(files)},seed=SEED,roles=ROLES,
        method='Historical. Rehearse on each of 14 TT2260 low trajectories. Use '
        'identical 4 x 24 whole movement probes per case around TT2051, stroke 40 '
        'or zero adjustment to the same TT2034 posture. Record practice curves '
        'and keep the best local residual. Reapply each of the 14 residuals to '
        'every other approach in training. Prefer actions with evidence of '
        'transfer by withholding the source shot from the estimate for its own '
        'residual. Direct choice from weighted public similarity vs global '
        'transfer rate or nearest coach success. Compare on ten TT2280 and ten '
        'TT2290 low shots, report cumulative union with hindsight and robustness '
        'of legal movements at plus and minus 1 mm initial height. Historical '
        'original live scores known. Test labels never enter action choice. '
        'No planning or simulator features in the deployed movement.',
        gate='Credit reuse for two extra practice wins by 24 attempts vs both controls '
        'and no deficit at 96. Seek eight distinct held cases with any transferred '
        'correction and at least five surviving both shifts. Pursue direct choice '
        'only with two more held wins than TT2051 and then-recorded, no panel '
        'regression, and no paired survival deficit vs TT2051.'))


def cases(m):
    with P.B.study():
        first = list(D.load(m,0))
    with X.study():
        rest = list(D.load(m,0))
    assert len({r[0]['prefix'] for r in first+rest})==61
    assert not set(r[0]['launch'] for r in first)&set(r[0]['launch'] for r in rest)
    with np.load(P.F.BANK) as f:
        bank = dict(f)
    model = {k:bank['motor_'+k] for k in ('base','x','coef')}
    data = []
    for r,p,w,c,latch in first+rest:
        t = w['ticks'][0]
        flight = W.V.flight(t['x'])
        if flight[1]>P.LIMIT:
            continue
        key = W.M.key(t,bank['center'])
        q,eta = P.K.predict(t['x'],bank)
        x,h,dt,vx,vy,vz = flight
        features = np.array([abs(x)/.11,h/.045,dt/.055,-np.sign(x)*vx/1.2,vy/.9,vz/.85])
        data.append((r,c,latch,t['ref'],q,eta,L.infer(key,model)[0],key,features))
    assert [r[0]['panel'] for r in data]==['tt2260']*N+['tt2280']*10+['tt2290']*10
    return data


def base(role,items):
    z = np.stack([r[6] for r in items])
    if role=='carry':
        return z
    return np.broadcast_to(L.get_base()[1],z.shape) if role=='start' else np.zeros_like(z)


def teach(i,measure):
    rng = np.random.default_rng(SEED+i)
    noise = rng.normal(size=(4,24,10))
    center,cov = np.zeros(10),np.eye(10)
    rounds = []
    for j,n in enumerate(noise):
        delta = center+n@np.linalg.cholesky(cov).T
        if not j:
            delta[0] = 0.
        else:
            delta[:5] = elite
        win,cost = measure(delta)
        rank = np.where(win,np.minimum(cost,-1.),cost)
        elite = delta[np.argsort(rank,kind='stable')[:5]]
        center = elite.mean(0)
        cov = .22*cov+.78*np.cov(elite.T)+.001*np.eye(10)
        rounds.append(np.stack([win,cost]))
    return elite[0],np.array(rounds)


def run(role):
    assert role in ROLES and all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(ROLES.index(role))
    items = cases(m)
    z = base(role,items)
    def motion(i,delta):
        ref,q,eta = items[i][3:6]
        return P.T.motion(ref,m.limits,q,eta,z[i]+delta)
    lessons,curves,results = [],[],[]
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(N):
            c,latch = items[i][1:3]
            def measure(d):
                s = D.score(a,sim,c,latch,motion(i,d))
                return s['legal'],P.T.C.F.B.cost(s)
            best,trials = teach(i,measure)
            lessons.append(best)
            curves.append(trials)
        print(role,'practice',np.array(curves)[:,:,0].any(2).sum(0),flush=True)
        delta = np.vstack([np.zeros(10),lessons])
        for i,(r,c,latch,*_) in enumerate(items):
            u = motion(i,delta)
            s,twist = C.trial(a,sim,c,latch,u)
            if i<N:
                assert bool(s['legal'][i+1])==bool(curves[i][:,0].any())
            shifts = np.zeros((N+1,2),bool)
            k = np.flatnonzero(s['legal'])
            if len(k):
                for j,dz in enumerate([-.001,.001]):
                    shifts[k,j] = D.score(a,sim,A.shifted(a,c,dz),latch,u[k])['legal']
            results.append(dict(legal=s['legal'],shifts=shifts,motion=twist,
                                approach=s['approach'],exit=s['exit']))
    f = ROOT/f'{role}.npz'
    np.savez_compressed(f,delta=delta,curves=curves,z=z,keys=[r[7] for r in items],
                        features=[r[8] for r in items],prefix=[r[0]['prefix'] for r in items],
                        **{k:np.stack([r[k] for r in results]) for k in results[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

"""Native teacher, driving up from the lower limits for low incoming balls."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2031_lob_geometry as L
from .tt4_transfer_trial import _read,_write,_hash

G = L.G
D,W,C = G.D,G.W,G.C
P = C.P
ROOT = Path('artifacts/tt2032_rising_stroke')
PLAN = ROOT/'protocol.json'
ROLES = ['drive','lob','ordinary']


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(L.__file__),L.PLAN,L.ROOT/'summary.json',G.M.ROOT/'summary.json',
             Path(C.F.B.__file__),Path(D.__file__),Path(P.E.__file__)]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),roles=ROLES,
        method='15 uncovered TT2015 arrivals. Practice powered rises from the low '
        'joint limits. Center on TT2031 drive or 1.15 s geometric lob posture '
        'and time. Compare cold TT1550 two-knot teacher. Four batches of 24, '
        'same innovations, five elites, same native contact cost. Check selected '
        'movement under 16 further perturbations. Actual approach used to place '
        'the first two searches. Teacher upper bounds only. No hidden inputs in '
        'deployed play. Retain actual exit speeds and radius on successes.',
        gate='Require at least five solutions, two more than both controls and '
        'two robust to 12 of 16 perturbations for a lob teacher advantage.'))


def motion(ref,limits,pose,eta,z):
    """Arrive at full speed instead of braking at the target posture."""
    z = np.atleast_2d(z)
    stride,lo,hi = limits[:,:5]
    side = 1. if pose[0]>0 else -1.
    center = np.array(pose)+z[:,:5]*[side*.095,.055,.055,.125,side*.16]
    ramp = np.clip(np.array([.046,.059,.059,.055,-.02])+z[:,5:]*[.032,.034,.034,.04,.035],
                   -.069,.069)*[side,1.,1.,1.,side]
    # Pan and wrist wind up. Shoulder and elbow start their lift close to impact.
    center[:,1:3] += .065
    target = np.broadcast_to(ref[:5],center.shape).copy()
    u = np.zeros((len(z),32,5))
    for j in range(32):
        phase = np.clip((j+1-eta)+np.array([2.,2.4,2.4,2.,1.6]),-5,5)
        goal = np.clip(center+phase*ramp,lo,hi)
        u[:,j] = np.clip((goal-target)/stride,-.8,.8)
        target += u[:,j]*stride
    return u


def practice(score,noise,verify):
    avg,cov = np.zeros(10),np.eye(10)
    trials = []
    for j,n in enumerate(noise):
        z = avg+n@np.linalg.cholesky(cov).T
        if not j:
            z[0] = 0.
        else:
            z[:5] = elite
        result = score(z)
        cost = C.F.B.cost(result)
        cost = np.where(result['legal'],np.minimum(cost,-1.),cost)
        elite = z[np.argsort(cost)[:5]]
        avg = elite.mean(0)
        cov = .22*cov+.78*np.cov(elite.T)+.001*np.eye(10)
        trials.append([int(result['approach'][:,18].sum()),int(result['legal'].sum())])
    test = score(verify+elite[0])
    a = test['approach'][0]
    radius = float(np.linalg.norm(np.cross(a[1:4]-a[4:7],a[7:10])))
    paid = bool(test['legal'][0])
    assert paid==any(k for _,k in trials)
    return dict(z=elite[0].tolist(),trials=trials,paid=paid,stable=int(test['legal'][1:].sum()),
        radius=radius,touch=bool(a[18]),exit=test['exit'][0,2:5].tolist(),
        landing=test['landing'][0].tolist(),approach=a.tolist())


def cases(m):
    return [v for group in W.GROUPS[3:] for v in group.load(m,0)]+list(C.H.load(m,'prior',0))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    d = L.load()
    meta = _read(G.M.ROOT/'summary.json')['rows']
    gap = [j for j,r in enumerate(meta) if not r['outcomes'][-1]]
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = W.V.R.Arm().coef
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        data = cases(m)
        for i in gap[slot::4]:
            r,pt,w,c,latch = data[i]
            t = w['ticks'][0]
            assert r['prefix']==_read(G.ROOT/'summary.json')['rows'][i]['prefix']
            rng = np.random.default_rng(20321212+i)
            noise = rng.normal(size=(4,24,10))
            verify = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
            row = dict(i=i,prefix=r['prefix'],launch=r['launch'],leg=r['leg'])
            for role,index in zip(ROLES,(0,2,None)):
                def score(z):
                    if index is None:
                        u = C.F.B.motion(t['x'],t['ref'],m.limits,coef,z)
                    else:
                        u = motion(t['ref'],m.limits,d['q'][i,index,0],d['ticks'][i,index,0],z)
                    return D.score(a,sim,c,latch,u)
                row[role] = practice(score,noise,verify)
            rows.append(row)
            print(i,r['launch'],[r[role]['stable'] if r[role]['paid'] else '-' for r in [row] for role in ROLES],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),rows=rows))


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(4)]
    parts = list(map(_read,paths))
    assert all(b['plan']==_hash(PLAN) for b in parts)
    rows = sorted([r for b in parts for r in b['rows']],key=lambda r:r['i'])
    assert len({v['i'] for v in rows})==len(rows)==15
    stats = {}
    for role in ROLES:
        legal = [r[role] for r in rows if r[role]['paid']]
        stats[role] = dict(legal=len(legal),robust=sum(r['stable']>=12 for r in legal),
            interior=sum(r['radius']<=.076 for r in legal),
            high=sum(r['exit'][2]>4 for r in legal))
    a,b,c = stats.values()
    return dict(pins=W.T.G.B.A.pins(paths+[PLAN]),stats=stats,rows=rows,
        passed=b['legal']>=max(5,a['legal']+2,c['legal']+2) and b['robust']>=2)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        print(s['stats'],s['passed'])
        _write(ROOT/'summary.json',s)
    else:
        globals()[sys.argv[1]](*sys.argv[2:])

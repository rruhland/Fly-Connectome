"""Measure direction and magnitude responses to coordinated joint motion."""
from pathlib import Path
import sys
from unittest.mock import patch
from time import process_time
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from scipy.stats import qmc
from . import tt1782_route_depth as H, tt1820_rapid_failures as A
from .tt4_transfer_trial import _read,_write,_hash

R,S,P = H.R,H.S,H.P
ROOT = Path('artifacts/tt1880_joint_impulse')
PLAN = ROOT/'protocol.json'
BATCHES = 4


def eligible(x):
    if x is None:
        return False
    _,z,t = A.V.flight(x)[:3]
    return bool(t*60<=17.5 and .95<=z<1.12)


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (R,H,H.C,S,A,A.V,R.X,R.U,P,P.T,P.E)]
    files += [Path(__file__),A.ROOT/'summary.json',A.Q.PLAN,A.J.rotary.MODEL,R.PLAN,
              S.PLAN,H.C.PLAN,H.C.DATA,H.C.ROOT/'summary.json',P.V.C.L.F.CPP]
    rows = [r for r in _read(A.ROOT/'summary.json')['rows'] if r['panel']!=1451
        and r['flight'][2]*60<=17.5 and .95<=r['flight'][1]<1.12]
    assert len(rows)==114
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cohort=[r['prefix'] for r in rows],method='All 114 earned TT1820 approaches '
        'with TT1730 onset flight time <=17.5 controls and z in [.95,1.12) on '
        'the panels with +6 teacher cuts. Compare early and terminal paired joint '
        'changes and 16 coordinated changes. Each application updates the servo '
        'and recomputes the finish, with stored optical readings. Commands use '
        'only public packets up to +6 and ordinary player drives thereafter. '
        'Measure native award, contact, direction and size of the velocity '
        'impulse on touched shots using the measured incident velocity. '
        'Compare to the hypothetical TT1825 change on 25 interior own-half '
        'failures in this selection. Include 50 wins. First 54 practice and '
        'last 60 separate historical transfer. No live claim.'))


def params():
    z = qmc.Sobol(10,scramble=True,seed=18801212).random_base2(3)*2-1
    return np.vstack((np.zeros(10),np.eye(10),-np.eye(10),z,-z))


def basis(x):
    lateral,_,t = A.V.flight(x)[:3]
    sign = 1. if lateral<0 else -1.
    b = np.zeros((10,32,5))
    end = int(np.clip(round(60*t)-6,4,12))
    split = max(2,end-4)
    scale = np.diag([.34*sign,.24,.30,.32,.24*sign])
    b[:5,:split] = scale[:,None,:]
    b[5:,split:end] = scale[:,None,:]
    return b


def items(m,cohort):
    available = {r['prefix']:(r,pt,w,c,l) for r,pt,w,c,l in H.items(m) if r['prefix'] in cohort}
    assert len(available)==len(cohort)
    for prefix in cohort:
        yield available[prefix]


def instrument(code):
    # The standard approach velocity is recorded AFTER the first contact
    # substep. Save its incident value instead, and replace unused joint
    # columns 10:13 with the paddle translation at impact.
    step = 'mj_step(model, d);'
    after = 'std::copy(d->qvel + vel, d->qvel + vel + 3, approach + 15);'
    assert code.count(step)==code.count(after)==1
    return code.replace(step, """
                    double incoming_copy[3];
                    mju_copy3(incoming_copy, d->qvel + vel);
                    mj_step(model, d);""").replace(after, """
                            mju_copy3(approach + 15, incoming_copy);
                            double twist[6];
                            mj_objectVelocity(model, d, mjOBJ_GEOM, blade, twist, 0);
                            mju_copy3(approach + 10, twist + 3);""")


def measure(a,sim,m,item,u):
    r,pt,w,c,l = item
    mem,tape,base = R.setup(m,r,pt,w)
    # Refresh all changed body-dependent drives. For slow strokes a release
    # can come later than control ten, so use the entire changed encoder trace.
    raw = [base]*len(u)
    for j in range(5):
        z,h = R.trial(a,sim,m,c,l,raw,u)
        cache = {}
        new = []
        for tr in h:
            key = tr[:,6:16].tobytes()
            if key not in cache:
                cache[key] = R.X.raw(m,mem,w,tape,'prior',tr)
            new.append(cache[key])
        if all(n==k and np.allclose(d,f,atol=1.e-10,rtol=0.) for (d,n),(f,k) in zip(raw,new)):
            break
        raw = new
    else:
        raise AssertionError(('unstable',r['launch']))
    assert z['legal'][0]==r['paid'] and bool(z['approach'][0,18])==r['touched']
    check = R.check(pt,r['leg'],z,h,0) if r['touched'] else None
    if check:
        assert max(check['exit'],check['joints'])<1.e-7
        inc = pt['placements']['delivered'][r['leg']]['near_contact']['incoming']
        check['incident'] = float(np.max(abs(z['approach'][0,15:18]-inc)))
        assert check['incident']<1.e-7,check
    return z,dict(passes=j+1,check=check)


def run(slot):
    i = int(slot)
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    cohort = plan['cohort'][i::BATCHES]
    start = process_time()
    P.S.C.worker([i])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    arm = A.J.rotary.Arm()
    rows,out = [],[]
    inject = P.V.C.B.inject
    R.compiler.cache_clear()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(
            P.V.C.B,'inject',lambda src:instrument(inject(src))):
        for item in items(m,cohort):
            r,pt,w,c,l = item
            t = w['ticks'][:7]
            x = t[0]['x']
            assert eligible(x)
            u = np.einsum('ij,jkl->ikl',params(),basis(x))
            z,note = measure(a,sim,m,item,u)
            key = A.V.features(t,arm)
            rows.append(dict(launch=r['launch'],leg=r['leg'],prefix=r['prefix'],x=x,
                q=t[-1]['q'],prev=t[-2]['q'],ref=t[-1]['ref'],history=key['history'].tolist(),
                moving=key['moving'].tolist(),**note))
            out.append({k:z[k] for k in ('legal','approach','exit','landing')})
            print(i,len(rows),r['launch'],note['passes'],int(z['legal'].sum()),round(process_time()-start,2),flush=True)
    f = ROOT/f'part-{i}.npz'
    np.savez_compressed(f,params=params(),**{k:np.stack([v[k] for v in out]) for k in out[0]})
    _write(ROOT/f'part-{i}.json',dict(protocol=_hash(PLAN),data=_hash(f),rows=rows,cpu=process_time()-start))


def load():
    plan = _read(PLAN)
    cases = {}
    for i in range(BATCHES):
        f = ROOT/f'part-{i}.npz'
        s = _read(ROOT/f'part-{i}.json')
        assert s['protocol']==_hash(PLAN) and s['data']==_hash(f)
        with np.load(f) as d:
            np.testing.assert_array_equal(d['params'],params())
            data = {k:d[k] for k in ('legal','approach','exit','landing')}
        for j,r in enumerate(s['rows']):
            cases[r['prefix']] = (r,{k:v[j] for k,v in data.items()})
    rows,d = zip(*(cases[k] for k in plan['cohort']))
    assert len(cases)==114 and {r['launch'] for r in rows[:54]}.isdisjoint(r['launch'] for r in rows[54:])
    return rows,{k:np.stack([x[k] for x in d]) for k in d[0]}


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

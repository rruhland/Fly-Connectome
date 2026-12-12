"""Calibrate mirrored equilibrium offsets on paired legal feedback."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc

from . import tt1630_equilibrium as E, tt1600_late_cuts as T
from .tt4_transfer_trial import _read, _write, _hash

A,D,P = E.A,E.D,E.P
ROOT = Path('artifacts/tt1631_posture_practice')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','plain','common','local','shuffled','always','cold','online']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(E.__file__),Path(T.__file__),E.PLAN,E.ROOT/'summary.json',
             T.PLAN,T.DATA,T.ROOT/'summary.json']
    files += [Path(r['f']) for r in _read(T.ROOT/'summary.json')['rows']]
    z = 2*qmc.Sobol(5,scramble=True,seed=16311212).random_base2(5)-1
    trims = np.vstack([np.zeros(5),z*[.115,.065,.14,.21,.15]])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        trims=trims.tolist(),roles=ROLES,method='Preserve TT1630 linear readout and lead 2. '
        'Practice 32 shared fixed postural offsets and zero with a mirrored pan and roll. '
        'Use outcomes on 82 mixed and 40 earlier approaches. At +6 select the offset '
        'with highest weighted paired awards on alerted training shots, using global '
        'weights, local weights or a fixed shuffle. Online adds only prior completed '
        'incumbent outcomes for the alert. Cold uses just earlier held alert experience. '
        'No lookahead. All 29 TT1543 incumbent physical follow-ups, after inspecting '
        'baseline fault counts. Isolated arrivals only, no policy continuation.',
        gate='Local online saves at least two net, loses <=1 and beats common, shuffled '
        'and cold. Report zero offset under same frozen alert and unconditional local.'))


def items(m):
    yield from E.cases(m)
    for r,c in T.load(m):
        pt = D.read(Path(r['f']))['points'][r['j']]
        yield r,pt,pt['windows'][r['k']],c,r['latch']


def options(goal,sign,offsets):
    return np.array(goal)+np.array(offsets)*[sign,1.,1.,1.,sign]


def choose(train,past,x):
    case = dict(early=x)
    alert = A.predict(train,case)>.5
    online = A.predict(train+past,case)>.5
    cold = A.predict(past,case)>.5
    practice = [r for r in train if r['alert']>.5]
    y = np.array([r['legal'] for r in practice],float)
    delta = y[:,1:]-y[:,:1]
    d = np.linalg.norm(np.array([r['early'] for r in practice])-x,axis=1)
    w = np.exp(-.5*(d/4.)**2)
    def best(weights):
        score = weights@delta-.5*np.sqrt((weights**2)@(delta**2))
        return int(score.argmax())+1
    local = best(w)
    common = best(np.ones(len(w)))
    shuffled = best(np.random.default_rng(16311212).permutation(w))
    return [0,int(alert),common*int(alert),local*int(alert),shuffled*int(alert),local,
            local*int(cold),local*int(online)]


def report(rows):
    train,test = rows[:122],rows[122:]
    assert len(test)==29
    for k in ('launch','release'):
        assert {r[k] for r in train}.isdisjoint(r[k] for r in test)
    picks,selected,past = [],[],[]
    for r in test:
        y = r['legal']
        idx = choose(train,past,r['early'])
        picks.append(idx)
        selected.append(dict(legal=[y[i] for i in idx]))
        past.append(dict(early=r['early'],fault=int(not y[0])))
    policy = E.stats(selected)
    v = policy['legal']
    ok = v[7]>=v[0]+2 and policy['lost'][7]<=1 and v[7]>max(v[2],v[4],v[6])
    return dict(training=E.stats(train),held=E.stats(test),policy=policy,picks=picks,passed=ok)


def run():
    start = process_time()
    p,base = _read(PLAN),_read(E.PLAN)
    assert all(_hash(Path(f))==h for plan in (p,base) for f,h in plan['pins'].items())
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    history = _read(E.ROOT/'summary.json')['rows']
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(items(m)):
            t = E.example(r,pt,w,base['center'],False)
            train = E.exclude(history[:82],t)
            t['alert'] = A.predict(train,t)
            goal = E.readout(train,t['early'],t['sign'],base['center'])[3]
            goals = options(goal,t['sign'],p['trims'])
            commands = E.drive(w['ticks'][6]['ref'],goals,m.limits)
            tape = D.tape(pt,w['t']+6)
            z = D.score(a,sim,c,latch,np.concatenate([tape[None],commands]))
            assert z['legal'][0]==r['paid']
            if i<len(history):
                assert r['prefix']==history[i]['prefix'] and z['legal'][1]==history[i]['legal'][5]
                np.testing.assert_array_equal(goal,history[i]['goals'][3])
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['exit'],rtol=0,atol=1.e-7)
            t.update(legal=z['legal'].tolist(),hit=(z['approach'][:,18]>0).tolist(),
                     goal=goal.tolist())
            rows.append(t)
            if i%10==0:
                print(i,round(process_time()-start,2),flush=True)
    result = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,result=result,cpu=process_time()-start))
    print(result)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()

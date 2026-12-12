"""Fit one shared feedback-drive correction on 29 approaches and test on sixty others."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt915_high_rehearsal as L,tt944_posture_warning as W
from .tt4_transfer_trial import _read,_write,_hash

U = L.U
ROOT = Path('artifacts/tt946_shared_drive')
PLAN = ROOT/'protocol.json'
SEED = 946121226


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(W.PLAN)['pins']
    pins.update(_read(L.PLAN)['pins'])
    files = [Path(__file__),Path(W.__file__),Path(L.__file__),W.PLAN,W.ROOT/'summary.json',L.PLAN]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,seed=SEED,
        method='All 89 TT944 right approaches. Fit a single time-dependent '
        'five-joint shift across the whole training cohort instead of '
        'finding a separate demonstration for each miss. Each attempted '
        'policy receives all successes and failures. Recover incumbent '
        'feedback drives from recorded public commands and encoder '
        'histories for offline rehearsal only. Rehearse from +7 using '
        'TT915 nominal optics and body. No hidden ball, contact or spin. '
        'Use opposing Gaussian variation, three rounds of 24, elite six. '
        'Two temporal components per joint over the next eight commands. '
        'Optimize legal count minus extra cost for spoiling prior wins. '
        'Score gains relative to the nominal incumbent. Check reversal, '
        'transfer and fidelity to native labels on TT874 and TT908 once. '
        'No game claims or learner access to the training grader.',
        gate='Require training label agreement >=80 percent and at least '
        'eight true misses correctly graded. If so fit exactly once. For '
        'native test require >=3 net training gains, >=4 net on test, '
        'at most two test regressions, both test groups nonnegative, '
        'better than reversal and >=80 percent test agreement. Stop '
        'on failure without step size or feature sweeps.'))


@lru_cache(maxsize=50)
def game(f):
    return _read(Path(f))


def prepare(m,r):
    g = game(r['job']['f'])
    pt = g['point'] if 'point' in g else g['points'][r['job']['j']]
    w = pt['windows'][r['k']]
    h = w['pre']+w['ticks'][:8]
    U.E.D.T.fast.load_state(U.T.grader,h,len(h)-1)
    q,prev,ref = map(np.array,(h[-1]['q'],h[-2]['q'],h[-1]['ref']))
    d = np.zeros((20,5))
    for j,v in enumerate(w['ticks'][7:27],7):
        body = L.D.F.B.body(v['q'],w['ticks'][j-1]['q'],v['ref'])
        d[j-7] = np.asarray(pt['actions'][w['t']+j][:5])+m.actor.gain@body
    return d,(U.T.grader,m.actor.gain,q,prev,ref,m.limits[0])


def evaluate(m,rows,z):
    basis = np.zeros((20,2))
    basis[:8] = np.cos(np.outer((np.arange(8)+.5)*np.pi/8,np.arange(2)))
    delta = basis@z
    out = []
    for r in rows:
        d,args = prepare(m,r)
        out.append(L.grade(args[0],d+delta,*args[1:])[0])
    return np.stack(out)


def fidelity(rows,a):
    y = np.array([r['paid'] for r in rows])
    ok = (a[:,0,1].astype(bool)==y)
    return dict(n=len(y),wins=int(sum(y)),agreement=float(ok.mean()),miss=int(sum(~y&ok)))


def fit(m,rows,rng):
    zero = np.zeros((1,2,5))
    center = zero.copy()
    spread = np.full_like(center,.14)
    history = []
    for _ in range(3):
        noise = rng.normal(size=(12,2,5))*spread
        params = np.concatenate([zero,center+noise,center-noise])
        a = evaluate(m,rows,params)
        ok = a[:,:,1]
        lost = (ok[:,0,None]-ok).clip(min=0).sum(0)
        cost = -ok.sum(0)+lost+.1*np.tanh(a[:,:,0]/20).mean(0)+.05*(params**2).sum((1,2))
        idx = np.argsort(cost)
        elite = params[idx[:6]]
        center = elite.mean(0)[None]
        spread = np.maximum(.025,elite.std(0)[None])
        history.append(dict(params=params.tolist(),grades=a.tolist(),cost=cost.tolist()))
        print('fit',ok[:,0].sum(),ok[:,idx[0]].sum(),lost[idx[0]],flush=True)
    z = min((v,i,j) for i,r in enumerate(history) for j,v in enumerate(r['cost']))
    return np.array(history[z[1]]['params'][z[2]]),history


def score(a):
    y = a[:,:,1].astype(int)
    old,new,rev = y.sum(0).tolist()
    return dict(old=old,new=new,rev=rev,net=new-old,lost=int(sum(y[:,0]>y[:,1])))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    L.compiled()
    U.init()
    t = process_time()
    m = W.G.motor('combined')
    rows = _read(W.ROOT/'summary.json')['rows']
    train = [r for r in rows if r['job']['tag'] in ('trio','combined')]
    test = [r for r in rows if r not in train]
    assert (len(train),len(test))==(29,60)
    y = evaluate(m,train,np.zeros((1,2,5)))
    f = fidelity(train,y)
    summary = dict(protocol=_hash(PLAN),initial=y.tolist(),train_fidelity=f,advance=False)
    print(f,flush=True)
    if f['agreement']>=.8 and f['miss']>=8:
        w,h = fit(m,train,np.random.default_rng(p['seed']))
        z = np.stack([np.zeros_like(w),w,-w])
        a,b = evaluate(m,train,z),evaluate(m,test,z)
        assert np.array_equal(a[:,:1],y)
        groups = {tag:score(b[[r['job']['tag']==tag for r in test]]) for tag in ('expanded','old')}
        v,u = score(a),score(b)
        tf = fidelity(test,b)
        ok = (v['net']>=3 and u['net']>=4 and u['lost']<=2 and u['new']>u['rev'] and
               min(q['net'] for q in groups.values())>=0 and tf['agreement']>=.8)
        _write(ROOT/'training.json.gz',dict(history=h,a=a.tolist(),b=b.tolist()))
        summary.update(weights=w.tolist(),training=_hash(ROOT/'training.json.gz'),train=v,test=u,
                       test_fidelity=tf,groups=groups,advance=ok)
        print(v,u,tf,groups,ok)
    summary['cpu'] = process_time()-t
    _write(ROOT/'summary.json',summary)


if __name__=='__main__':
    globals()[sys.argv[1]]()

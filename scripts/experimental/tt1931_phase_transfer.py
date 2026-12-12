"""Direct phase-normalized reference trajectories on historical rapid arrivals."""
from pathlib import Path
from time import process_time
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)

import numpy as np
from scipy.stats import qmc

from . import tt1930_phase_bank as B
from .tt4_transfer_trial import _hash, _read, _write

S, D, P = B.S, B.S.D, B.S.P
ROOT = Path('artifacts/tt1931_phase_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','local','mean','trained','reverse','conditional','shuffled','gated']
N = 46


def design():
    ROOT.mkdir()
    files = [Path(__file__),B.BANK,B.ROOT/'summary.json',S.ROOT/'summary.json',S.PLAN,S.R.PLAN,
             S.T.T.PLAN,Path(S.__file__),Path(D.__file__),P.V.C.L.F.CPP]
    _write(PLAN,dict(pins=B.A.pins(files),roles=ROLES,method=
        'Estimate a mirrored reference curve at +6 by locally weighted linear regression on '
        'TT1930. Native teacher tries 64 paired stages of smooth offsets to each common '
        'phase curve. Select one correction maximizing legal returns minus one extra '
        'penalty per loss across the TT1741 first 46. Compare reversed, zero, local '
        'average and conditional variants. Conditional selects by the same criterion with '
        'an optical similarity kernel, control shuffles training assignment. Gated keeps '
        'conditional when the earlier kernel failure estimate exceeds .5. Compare all 39 '
        'later arrivals, isolated only. No feedback, lookahead or search during execution. '
        'Teacher outcomes enter fitting only, prior tape used for comparison only.',
        gate='Primary gated choice needs at least two net later saves with <=1 loss '
        'and more awards than shuffled. Diagnostic coverage target 15 later faults.'))


def proposals():
    v = 2*qmc.Sobol(10,seed=19311212).random_base2(6)-1
    return np.vstack([np.zeros(10),v,-v])*np.tile([.12,.065,.10,.16,.12],2)


def curves(ticks,bank):
    key,side,eta = B.key(ticks)
    dx = bank['key']-key
    d2 = np.sum(dx**2,axis=1)
    idx = np.argsort(d2,kind='stable')[:120]
    w = np.exp((d2[idx[0]]-d2[idx])/4.)
    w /= w.sum()
    x = dx[idx]
    y = bank['path'][idx].reshape(len(idx),-1)
    avg = w@y
    center = w@x
    a = (x-center).T*w
    fit = np.linalg.solve(a@x+.085*np.eye(x.shape[1]),a@y)
    local = avg-center@fit
    times = np.arange(1,33)*10/eta-1.
    paths = np.array([B.warp(p.reshape(-1,5),times) for p in (local,avg)])
    return key,side,eta,paths


def drive(tick,limits,side,eta,path,z):
    """A two-stage offset follows the entire historical movement at the new speed."""
    step,lo,hi = limits[:,:5]
    z = np.atleast_2d(z)
    phase = np.clip(np.arange(1,33)/eta,0.,1.)[:,None]
    fade = phase**2*(3.-2.*phase)
    change = (1.-fade)*z[:,None,:5]+fade*z[:,None,5:]
    target = np.clip(B.M.fold(path+change,side,B.CENTER),lo,hi)
    ref = np.broadcast_to(tick['ref'][:5],target[:,0].shape).copy()
    tape = np.empty_like(target)
    for i in range(32):
        tape[:,i] = np.clip((target[:,i]-ref)/step,-.8,.8)
        ref += step*tape[:,i]
    return tape


def choose(keys,y,q):
    weight = np.exp(-np.sum((keys[:,:6]-q[:6])**2,axis=1)/3.)
    score = y[:,1:].astype(float)-(~y[:,1:]&y[:,:1])
    shuffle = np.random.default_rng(1931).permutation(len(y))
    def pick(w):
        return int(np.argmax(w@score))
    return pick(np.ones(len(y))),pick(weight),pick(weight[shuffle]),bool(weight@(1.-y[:,0])>.5*weight.sum())


def stats(y):
    return dict(n=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
            lost=(~y&y[:,:1]).sum(0).tolist(),coverage=int((y.any(1)&~y[:,0]).sum()))


def run():
    start = process_time()
    for plan in (PLAN,B.ROOT/'summary.json',S.PLAN,S.T.T.PLAN,S.R.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(plan)['pins'].items())
    with np.load(B.BANK) as f:
        bank = dict(f)
    prior = _read(S.ROOT/'summary.json')['rows']
    for k in ['launch','release']:
        assert set(bank[k]).isdisjoint(r[k] for r in prior)
        assert {r[k] for r in prior[:N]}.isdisjoint(r[k] for r in prior[N:])
    P.S.C.worker([2])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    z = proposals()
    rows,keys,legal,test = [],[],[],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in S.items(m):
            if D.B.family(w['ticks'][0]['x'])=='other':
                continue
            i = len(rows)
            ref = prior[i]
            assert r['prefix']==ref['prefix']
            ticks = w['ticks'][:7]
            x,s,eta,paths = curves(ticks,bank)
            rates = drive(ticks[6],m.limits,s,eta,paths[0],z)
            avg = drive(ticks[6],m.limits,s,eta,paths[1],z[0])
            moves = np.concatenate([D.tape(pt,w['t']+6)[None],rates,avg])
            picks = None
            if i>=N:
                j,k,h,gate = choose(np.array(keys[:N]),np.array(legal[:N]),x)
                rev = 0 if not j else (j+63)%128+1
                picks = [0,1,len(moves)-1,j+1,rev+1,k+1,h+1,k+1 if gate else 0]
            result = D.score(a,sim,c,latch,moves)
            y = result['legal']
            assert y[0]==r['paid'] and bool(result['approach'][0,18])==r['touched']
            if ref['check']:
                v = next(e['velocity'] for e in pt['events'] if e['step']>w['t']
                         and e.get('collider')=='learner_racket')
                np.testing.assert_allclose(result['exit'][0,2:5],v,atol=1.e-7,rtol=0.)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],panel=ref['panel'],
                             picks=picks,paid=y[picks].tolist() if picks else None))
            legal.append(y[:-1])
            keys.append(x)
            if picks:
                test.append(y[picks])
            if len(rows)%10==0:
                print(len(rows),round(process_time()-start,1),flush=True)
    y = np.array(legal)
    assert y.shape==(85,130)
    dev,later = stats(y[:N]),stats(y[N:])
    score = stats(np.array(test))
    v = score['legal']
    ok = v[-1]>=v[0]+2 and v[-1]>v[-2] and score['lost'][-1]<=1
    data = ROOT/'results.npz'
    np.savez_compressed(data,keys=keys,legal=y,z=z)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(data),train=dev,later=later,
        score=score,passed=ok,rows=rows,cpu=process_time()-start))
    print(score,dev['coverage'],later['coverage'],ok)


if __name__=='__main__':
    for action in sys.argv[1:]:
        globals()[action]()

"""Measure timing tolerance while keeping the original practice budget."""
from pathlib import Path
import multiprocessing as mp
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2073_protect_centers as C
from .tt4_transfer_trial import _hash,_read,_write

Q,L = C.Q,C.L
ROOT = Path('artifacts/tt2074_phase_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (C,Q,L,C.S,C.T)]+[Path(__file__),
        C.PLAN,C.DATA,C.ROOT/'summary.json',L.PLAN,L.DATA,C.S.DATA]
    _write(PLAN,dict(pins=L.W.T.G.B.A.pins(paths),
        method='At each earlier approach practice the center and four opposite '
        'pairs. Reissue the best four at both one control early and one late. '
        'Prefer nominal winners that also win both reissues when fitting the '
        'next direct movement. 17 trials per round per approach including '
        'reissues. Compare TT2051 using the same budget for nominal probes only, '
        'plus a nine-probe control without reissues. Keep old best-first weight. '
        'No phase perturbation during deployment.',
        gate='Require better timing-stable awards and no nominal loss vs both '
        'controls on 142. Also no loss vs TT2051 on 71 or the 11 repeated changes.'))


def learn(x,z0,evaluate):
    rng = np.random.default_rng(L.SEED)
    center = np.broadcast_to(z0,(len(x),2,10)).copy()
    rounds,shifts = [],[]
    for i,scale in enumerate(L.SCALES):
        dz = rng.normal(0,scale,(len(x),8,10))[:,:4]
        noise = np.concatenate([np.zeros((len(x),1,10)),dz,-dz],axis=1)
        z = center[:,:,None]+noise[:,None]
        obs = evaluate(z.reshape(len(x),18,10),(0,)).reshape(len(x),5,2,9).transpose(0,2,1,3)
        rounds.append(obs)
        paid,cost = obs[:,1,0],obs[:,1,1]
        idx = np.argsort(np.where(paid,np.minimum(cost,-1.),np.maximum(cost,0.)),kind='stable')[:,:4]
        chosen = np.take_along_axis(z[:,1],idx[:,:,None],axis=1)
        off = evaluate(chosen,(-1,1))[:,0].reshape(len(x),2,4)
        shifts.append(off)
        print(i,obs[:,:,0,0].sum(0),flush=True)
        # Unmeasured resilience of an untested candidate is treated as zero.
        robust = np.zeros_like(paid)
        np.put_along_axis(robust,idx,off.sum(1),axis=1)
        base = obs[:,0,:3]
        ranked = obs[:,1,:3].copy()
        ranked[:,1] = np.where(paid,cost-25*robust,cost)
        ranked[:,0] *= (robust==(paid*robust).max(axis=1,keepdims=True)) | (paid.sum(1,keepdims=True)==0)
        # Never replace a nominal win by a nominal loss.
        mask = (paid.sum(1)>0)&(ranked[:,0].sum(1)==0)
        ranked[mask] = obs[mask,1,:3]
        models = []
        for j,score in enumerate((base,ranked)):
            m = L.fit(x,L.update(center[:,j],noise,score))
            center[:,j] = L.infer(x,m)
            models.append(m)
    return np.stack(rounds),np.stack(shifts),models


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    rows,x,y,n = Q.G.load()
    prev,z0,_ = L.get_base()
    np.testing.assert_array_equal(x[:133],prev)
    out = {}
    with mp.get_context('fork').Pool(4) as pool:
        r,off,models = learn(prev,z0,lambda z,t:C.measure(pool,'old',prev,z,t))
        for name,s in [('old',slice(133)),('new',slice(133,n)),('later',slice(n,None))]:
            z = np.stack([L.infer(x[s],m) for m in models],axis=1)
            phase = (0,-1,1) if name=='later' else (0,)
            out[name] = C.measure(pool,name,x[s],z,phase).reshape(len(z),5,len(phase),2)
            print(name,out[name][:,0,0].sum(0),flush=True)
    np.savez_compressed(DATA,records=r,off=off,x=prev,base=np.stack([m['base'] for m in models]),
        coef=np.stack([m['coef'] for m in models]),**out)


def report():
    with np.load(DATA) as d:
        old,new,later = d['old'],d['new'],d['later']
    ref = _read(C.ROOT/'summary.json')['stats']['original']
    rows = _read(C.T.G.M.ROOT/'summary.json')['rows']
    repeated = [i for i,r in enumerate(rows) if r['multiple'] and r['previous_multiple']]
    with np.load(C.S.DATA) as f:
        prior = f['legal'][:,3].astype(bool)
    stats = dict(original=ref)
    for j,k in enumerate(['nine','phase']):
        y = later[:,0,:,j].astype(bool)
        stats[k] = dict(old=int(old[:,0,0,j].sum()),new=int(new[:,0,0,j].sum()),
            later=int(y[:,0].sum()),repeat=int(y[repeated,0].sum()),stable=int(y.all(1).sum()),
            saved=int((y[:,0]&~prior).sum()),lost=int((~y[:,0]&prior).sum()))
    a,b,c = stats.values()
    passed = (c['stable']>max(a['stable'],b['stable']) and c['later']>=max(a['later'],b['later'])
        and c['new']>=a['new'] and c['repeat']>=a['repeat'])
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats,passed=passed)


if __name__=='__main__':
    design()
    run()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)

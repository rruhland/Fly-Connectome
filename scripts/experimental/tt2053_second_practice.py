"""Test reuse of a learned policy, feedback from failures, and retention."""
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2052_policy_transfer as S
from .tt4_transfer_trial import _hash,_read,_write

L,G,T,W,F,D,K = S.L,S.G,S.T,S.W,S.F,S.D,S.K
ROOT = Path('artifacts/tt2053_second_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'motor.npz'
SEED = 20531212
SCALES = (.60,.50,.40)
MODES = ('carry','restart','anchors','wins')
N = L.N


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(L.__file__),Path(S.__file__),L.PLAN,L.DATA,S.PLAN,S.DATA,
             S.ROOT/'summary.json',G.PLAN]+L.A.paths()
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),modes=MODES,scales=SCALES,seed=SEED,
        method='Three equal practice rounds of 17 attempts on the 71 extra TT2041 '
        'approaches. Compare starting from the TT2051 motor with starting from '
        'stroke 40 using the same optics. Learn an additive residual. Anchors '
        'constrain the residual to zero on the 133 earlier inputs. Wins starts '
        'from TT2051, omits shifts on wholly unsuccessful batches and ranks legal '
        'attempts without departure quality. Use matched innovations. Test all '
        'unaltered earlier cases and 142 later cases after practice. No earlier '
        'or later outcome fed to second training. Archive only.',
        gate='Credit prior experience if carry exceeds restart by five after one '
        'round on 71 and retains an advantage on 142. Credit anchors if fewer '
        'old wins lost while within two of carry on 71 and 142. Credit detailed '
        'failure and quality feedback if carry beats wins on 71 and 142.'))


@lru_cache(None)
def environment():
    slot = (mp.current_process()._identity[-1]-1)%4
    a,m,sim = L.setup(slot)
    return a,m,sim,F.E.bank()[2]


@lru_cache(None)
def packets(panel):
    _,m,_,optics = environment()
    if panel=='new':
        items = {}
        for slot in range(4):
            with F.E.study(slot):
                for item in D.load(m,0):
                    items[item[0]['prefix']] = item
        data = (items[r['prefix']] for r in L.A.extra()[0][:71])
    elif panel=='old':
        data = (v for group in W.GROUPS[:3] for v in group.load(m,0))
    else:
        assert panel=='later'
        data = S.samples(m)
    out = []
    for r,pt,w,c,latch in data:
        t = w['ticks'][0]
        out.append((c,latch,t['ref'],*K.predict(t['x'],optics),W.key([t],None,0)))
    return out


def piece(work):
    panel,slot,q,z = work
    a,m,sim,_ = environment()
    out = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for (c,latch,ref,pose,eta,x),key,moves in zip(packets(panel)[slot::4],q,z,strict=True):
            np.testing.assert_array_equal(x,key)
            s = D.score(a,sim,c,latch,T.motion(ref,m.limits,pose,eta,moves))
            out.append([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]])
    return out


def measure(pool,panel,x,z):
    tasks = [(panel,i,x[i::4],z[i::4]) for i in range(4)]
    result = np.empty((len(x),3,z.shape[1]))
    for i,v in enumerate(pool.map(piece,tasks)):
        result[i::4] = v
    return result


def initial(x):
    motor,_ = S.models()
    carry = L.infer(x,motor)
    z = np.broadcast_to(L.get_base()[1],carry.shape)
    return np.stack([carry,z,carry,carry],axis=1)


def adapt(full,n,base,center,noise,s):
    out = []
    for j,k in enumerate(MODES):
        obs = s[:,j]
        if k=='wins':
            obs = obs.copy()
            obs[:,1] = 1.-2*obs[:,0]
        delta = L.update(center[:,j],noise,obs)-base[N:n,j]
        if k=='wins':
            delta[~obs[:,0].any(1)] = (center[:,j]-base[N:n,j])[~obs[:,0].any(1)]
        if k=='anchors':
            correction = L.fit(full[:n],np.vstack([np.zeros((N,10)),delta]))
        else:
            correction = L.fit(full[N:n],delta)
        out.append(L.infer(full,correction))
    return base+np.stack(out,axis=1)


def learn(x,n,measure_new):
    base = initial(x)
    center = base[N:n]
    rng = np.random.default_rng(SEED)
    records = []
    for scale in SCALES:
        dz = rng.normal(0,scale,(n-N,8,10))
        noise = np.concatenate((np.zeros((len(dz),1,10)),dz,-dz),axis=1)
        batch = center[:,:,None]+noise[:,None]
        s = measure_new(batch.reshape(n-N,-1,10)).reshape(n-N,3,len(MODES),17).transpose(0,2,1,3)
        records.append(s)
        print(scale,s[:,:,0,0].sum(0),flush=True)
        model = adapt(x,n,base,center,noise,s)
        center = model[N:n]
    return model,np.stack(records)


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    _,x,y,n = G.load()
    with mp.get_context('fork').Pool(4) as pool:
        model,records = learn(x,n,lambda z:measure(pool,'new',x[N:n],z))
        assert np.array_equal(records[0,:,1,0,0],y[N:n,L.START])
        results = []
        for panel,s in [('new',slice(N,n)),('old',slice(N)),('later',slice(n,None))]:
            out = measure(pool,panel,x[s],model[s])
            print(panel,out[:,0].sum(0),flush=True)
            results.append(out)
    np.savez_compressed(DATA,records=records,z=model,new=results[0],old=results[1],later=results[2])


def report():
    with np.load(DATA) as d:
        r = d['records']
        new,old,later = (d[k][:,0].astype(bool) for k in ('new','old','later'))
    original = S.models()[0]['final'][:,0,0].astype(bool)
    with np.load(S.DATA) as f:
        previous = f['legal'][:,3].astype(bool)
    stats = {}
    for j,k in enumerate(MODES):
        stats[k] = dict(curve=[int(v[:,j,0,0].sum()) for v in r]+[int(new[:,j].sum())],
            old=int(old[:,j].sum()),lost=int((original&~old[:,j]).sum()),
            later=int(later[:,j].sum()),saved=int((later[:,j]&~previous).sum()),
            spoiled=int((~later[:,j]&previous).sum()))
    a,b,c,w = stats.values()
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats,
        transfer=a['curve'][1]>=b['curve'][1]+5 and a['later']>b['later'],
        retention=c['lost']<a['lost'] and c['curve'][-1]>=a['curve'][-1]-2 and c['later']>=a['later']-2,
        quality=a['curve'][-1]>w['curve'][-1] and a['later']>w['later'])


if __name__=='__main__':
    design()
    run()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)

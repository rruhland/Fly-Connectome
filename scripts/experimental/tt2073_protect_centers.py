"""Ablate keeping an awarded center and practicing for more central contact."""
from pathlib import Path
import sys
import multiprocessing as mp
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2053_second_practice as Q
from .tt4_transfer_trial import _hash,_read,_write

L,S,T = Q.L,Q.S,Q.T
ROOT = Path('artifacts/tt2073_protect_centers')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'
MODES = ['protect','central']


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (Q,L,S,T,T.C.F.B)]+[Path(__file__),
        L.PLAN,L.DATA,L.ROOT/'summary.json',S.PLAN,S.DATA,S.ROOT/'summary.json']
    _write(PLAN,dict(pins=L.W.T.G.B.A.pins(files),modes=MODES,
        method='Identical initial 40, five rounds, 133 earlier approaches, '
        'TT2051 seed and 17 attempts each. Protect ranks the existing center '
        'first whenever legal instead of doubling the best ranked movement. '
        'Central keeps that rule and ranks other legal strokes for face center '
        'and landing quality. When none is legal, reward approaching the middle '
        'of the face. Fit the same public joint readout. Replay all on 142 '
        'later archived shots plus timing shifts, and on 71 separate TT2041 '
        'shots. Count both displacements and rescues vs TT2051, contacts and '
        'stable wins. Practice only, no teacher in player.',
        gate='Require at least four additional returns on 142 vs TT2051 without '
        'loss on 71 or fewer timing-stable wins, and no regression on 11 consecutive '
        'multi-change arrivals. Credit central only for beating protect too.'))


def measure_part(args):
    panel,slot,x,moves,phase = args
    a,m,sim,_ = Q.environment()
    out = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for (c,latch,ref,pose,eta,key),q,z in zip(Q.packets(panel)[slot::4],x,moves,strict=True):
            np.testing.assert_array_equal(q,key)
            u = np.concatenate([T.motion(ref,m.limits,pose,eta+off,z) for off in phase])
            s = Q.D.score(a,sim,c,latch,u)
            app = s['approach']
            gap = app[:,1:4]-app[:,4:7]
            radius = np.linalg.norm(np.cross(gap,app[:,7:10]),axis=1)
            out.append([s['legal'],T.C.F.B.cost(s),app[:,18],radius,np.linalg.norm(gap,axis=1)])
    return out


def measure(pool,panel,x,z,phase=(0,)):
    tasks = [(panel,i,x[i::4],z[i::4],phase) for i in range(4)]
    result = np.empty((len(x),5,len(phase)*z.shape[1]))
    for i,v in enumerate(pool.map(measure_part,tasks)):
        result[i::4] = v
    return result


def update(center,noise,obs,mode):
    a = obs[:,:3].copy()
    if mode=='central':
        # Separate the two practice objectives while retaining the award ordering.
        radius,gap = obs[:,3],obs[:,4]
        quality = np.maximum(0,a[:,1]+20*a[:,0])
        face = np.square(radius/.06)+np.square(np.maximum(0,gap-.07)/.06)
        quality = np.minimum(8.,.4*quality+face)
        a[:,1] = quality-20*a[:,0]
    assert mode in MODES
    a[a[:,0,0]>0,1,0] = -np.inf
    return L.update(center,noise,a)


def practice(x,z0,measure_batch):
    rng = np.random.default_rng(L.SEED)
    z = np.broadcast_to(z0,(len(x),len(MODES),10)).copy()
    records = []
    for i,scale in enumerate(L.SCALES):
        dz = rng.normal(0,scale,(len(x),8,10))
        noise = np.concatenate((np.zeros((len(x),1,10)),dz,-dz),axis=1)
        batch = z[:,:,None]+noise[:,None]
        obs = measure_batch(batch.reshape(len(x),-1,10)).reshape(len(x),5,len(MODES),17).transpose(0,2,1,3)
        records.append(obs)
        print(i,obs[:,:,0,0].sum(0),flush=True)
        motors = []
        for j,mode in enumerate(MODES):
            motor = L.fit(x,update(z[:,j],noise,obs[:,j],mode))
            z[:,j] = L.infer(x,motor)
            motors.append(motor)
    return np.stack(records),motors


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    rows,x,y,n = Q.G.load()
    prev,z0,_ = L.get_base()
    np.testing.assert_array_equal(x[:133],prev)
    old = S.models()[0]
    out = {}
    with mp.get_context('fork').Pool(4) as pool:
        r,motors = practice(prev,z0,lambda z:measure(pool,'old',prev,z))
        for j in range(len(MODES)):
            np.testing.assert_allclose(r[0,:,j,:3],old['records'][0],atol=1.e-9)
        for name,s in [('old',slice(133)),('new',slice(133,n)),('later',slice(n,None))]:
            z = np.stack([L.infer(x[s],m) for m in [old,*motors]],axis=1)
            phase = (0,-1,1) if name=='later' else (0,)
            out[name] = measure(pool,name,x[s],z,phase).reshape(len(z),5,len(phase),3)
            print(name,out[name][:,0,0].sum(0),flush=True)
    np.savez_compressed(DATA,records=r,x=prev,base=np.stack([m['base'] for m in motors]),
        coef=np.stack([m['coef'] for m in motors]),**out)


def report():
    with np.load(DATA) as d:
        old,new,later = d['old'],d['new'],d['later']
    original = S.models()[0]
    np.testing.assert_array_equal(old[:,0,0,0],original['final'][:,0,0])
    with np.load(S.DATA) as f:
        np.testing.assert_array_equal(later[:,0,:,0],f['legal'][:,3:])
    records = original['records']
    paid,off,excluded = [],[],[]
    for obs in records:
        ok = obs[:,0,0]>0
        rank = np.argsort(np.where(obs[:,0],np.minimum(obs[:,1],-1.),np.maximum(obs[:,1],0.)),kind='stable')
        paid.append(int(ok.sum()))
        off.append(int(np.sum(rank[ok,0]!=0)))
        excluded.append(int(np.sum(~(rank[ok,:5]==0).any(1))))
    rows = _read(T.G.M.ROOT/'summary.json')['rows']
    repeated = [i for i,r in enumerate(rows) if r['multiple'] and r['previous_multiple']]
    assert len(repeated)==11
    stats = {}
    for j,k in enumerate(['original',*MODES]):
        y = later[:,0,:,j].astype(bool)
        ref = later[:,0,0,0].astype(bool)
        stats[k] = dict(old=int(old[:,0,0,j].sum()),new=int(new[:,0,0,j].sum()),
            later=int(y[:,0].sum()),repeat=int(y[repeated,0].sum()),stable=int(y.all(1).sum()),
            saved=int((y[:,0]&~ref).sum()),lost=int((~y[:,0]&ref).sum()),
            missed=int((later[:,2,0,j]==0).sum()),rim=int(((later[:,2,0,j]>0)&
                (later[:,3,0,j]>.076)&~y[:,0]).sum()))
    a,b,c = stats.values()
    passed = [k for k,d in list(stats.items())[1:] if d['later']>=a['later']+4 and
        all(d[h]>=a[h] for h in ('new','repeat','stable')) and (k=='protect' or d['later']>b['later'])]
    return dict(plan=_hash(PLAN),data=_hash(DATA),paid=paid,off=off,excluded=excluded,stats=stats,passed=passed)


if __name__=='__main__':
    design()
    run()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)

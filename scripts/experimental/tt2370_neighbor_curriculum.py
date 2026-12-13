"""Carry verified strokes through an ordered sequence of actual practice arrivals."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.spatial.distance import cdist
from . import tt2367_reach_audit as A, tt2323_feedback_practice as P
from .tt4_transfer_trial import _hash,_read,_write

N,S = A.N,P.S
ROOT = Path('artifacts/tt2370_neighbor_curriculum')
PLAN = ROOT/'protocol.json'
INPUT = ROOT/'input.npz'
MODES = ('carry','shuffle','frozen','cold','wins','local')
SEED = 23701213


def verified():
    rows = [r for i in range(3) for r in _read(N.ROOT/f'part-{i}.json.gz')['rows'] if r['proof']]
    return sorted(rows,key=lambda r:r['i'])


def make_input():
    records = list(P.B.V.records())
    proofs = verified()
    assert len(records)==77 and len(proofs)==13
    x = np.stack([S.W.key([w['ticks'][0]],None,0) for _,_,_,_,w in records])
    launches = np.array([r['launch'] for _,_,r,_,_ in records])
    prefix = np.array([r['prefix'] for _,_,r,_,_ in records])
    anchor = np.array([v['i'] for v in proofs])
    assert not set(launches[:14])&set(launches[14:])
    assert np.array_equal(prefix[anchor],[v['prefix'] for v in proofs])
    with np.load(S.P.F.BANK) as f:
        base = S.L.infer(x,{k:f['motor_'+k] for k in ('base','coef','x')})
    # Grow the set of lessons outward from the previously acquired movements.
    dist = cdist(x,x)
    order = []
    pending = list(range(14,77))
    while pending:
        idx = np.argmin(dist[pending][:,anchor.tolist()+order].min(1))
        order.append(pending.pop(idx))
    mixed = np.random.default_rng(SEED).permutation(np.arange(14,77))
    rows,_,_,n = S.L.G.load()
    with np.load(S.P.ROOT/'carry.npz') as f:
        ids = np.flatnonzero(f['groups']==1)
        later = [rows[j+n] for j in f['ids'][ids]]
        np.testing.assert_array_equal([r['prefix'] for r in later],f['prefix'][ids])
        keep = [r['launch'] not in launches for r in later]
        test = ids[keep]
        held = f['x'][test]
        prior = S.L.infer(held,S.P.F.Q.S.models()[0])
    return dict(x=x,base=base,anchor=anchor,z=np.array([r['z'] for r in proofs]),
        launches=launches,prefix=prefix,order=order,mixed=mixed,test=test,held=held,prior=prior,
        held_launches=[r['launch'] for r,ok in zip(later,keep) if ok])


def design():
    ROOT.mkdir()
    np.savez_compressed(INPUT,**make_input())
    files = [Path(m.__file__) for m in (A,N,S,P,P.B,P.G,S.P,S.W,S.W.M,S.P.T)]
    files.extend([Path(__file__),INPUT,A.ROOT/'summary.json',N.PLAN,P.PLAN,S.P.PLAN,
                  S.P.ROOT/'carry.npz',S.P.F.BANK,P.G.PLAN])
    p = _read(P.PLAN)
    pins = {**p['pins'],**_read(A.ROOT/'summary.json')['pins'],**_read(S.P.PLAN)['pins'],
            **S.W.T.G.B.A.pins(files)}
    _write(PLAN,dict(pins=pins,seed=SEED,modes=MODES,
        method='Historical. Start with 13 TT2366 verified absolute joint adjustments. '
        'Order 20 rapid and 43 drill arrivals by distance to the growing set of '
        'earlier public optical and body keys. Ignore same-launch benefits in '
        'a separate accounting. Carry stores first wins and negative examples. '
        'Refrain from repeating a stored movement if a closer arrival failed '
        'with that exact movement. Compare shuffled order, frozen archive, '
        'cold without initial examples, success storage alone and independent '
        'TT2051 practice. First attempts require just the key and prior motor. '
        'Six teacher attempts each. The next four are symmetric perturbations '
        'around the better of two starts by award then public TT2322 feedback. '
        'Use identical noise by arrival. Check retention and one direct action '
        'on 28 TT2270 later low arrivals disjoint by launch. No later test '
        'outcomes used for training. Prior development results inspected.',
        gate='Credit curriculum order if at least three extra first wins vs '
        'shuffle and no loss by six. Advance for direct transfer only with at '
        'least two additional later wins over TT2051 and over frozen, no '
        'paired deficit against either, and exact retention of all prior wins. '
        'Claim a benefit of negative storage or initialization only with more '
        'first wins and at least as many by six and on later tests.'))


class Memory:
    def __init__(self,mode,d):
        self.mode = mode
        self.good,self.bad = [],[]
        if mode not in ('cold','local'):
            self.good.extend((d['x'][k],z,int(k)) for k,z in zip(d['anchor'],d['z'],strict=True))

    def choose(self,x,prior):
        failed = {}
        for key,z in self.bad:
            ref = z.tobytes()
            failed[ref] = min(failed.get(ref,np.inf),float(np.sum((x-key)**2)))
        for dist,z,k in sorted(((float(np.sum((x-key)**2)),z,k) for key,z,k in self.good),
                               key=lambda r:r[0]):
            if dist<failed.get(z.tobytes(),np.inf):
                return z,k
        return prior,-1

    def observe(self,k,x,moves,paid):
        if self.mode in ('frozen','local'):
            return
        if paid.any():
            self.good.append((x,moves[np.argmax(paid)],int(k)))
        if self.mode!='wins':
            self.bad.extend((x,z) for z,v in zip(moves,paid,strict=True) if not v)


def lesson(k,first,prior,measure):
    rng = np.random.default_rng(SEED+int(k))
    alternative = prior if not np.array_equal(first,prior) else prior+.5*rng.normal(size=10)
    start = np.stack([first,alternative])
    win,grade = measure(start,True)
    best = int(np.argmax(np.where(win,2.,grade)))
    direction = np.random.default_rng([SEED,int(k),1]).normal(size=(2,10))
    moves = np.vstack([start,start[best]+.5*direction,start[best]-.5*direction])
    second,_ = measure(moves[2:],False)
    return moves,np.r_[win,second],grade


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with np.load(INPUT) as pack:
        d = dict(pack)
    train = P.B.load()
    models = {mode:P.G.train(train,mode) for mode in ('body','command')}
    a,m,sim = S.L.setup(slot)
    rapid = S.cases(m)
    drill = P.U.sources(m)
    records = list(P.B.V.records())
    optics = P.U.D.Z.E.bank()[2]
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for mode in MODES[slot::3]:
            mem = Memory(mode,d)
            rows = []
            for k in d['mixed' if mode=='shuffle' else 'order']:
                t = records[k][-1]['ticks'][0]
                if k<34:
                    r,c,latch,ref,q,eta,*_ = rapid[k]
                else:
                    r,_,w,c,latch = drill[k-34]
                    ref = t['ref']
                    q,eta = S.P.K.predict(t['x'],optics)
                assert r['prefix']==d['prefix'][k]
                def motion(z):
                    return S.P.T.motion(ref,m.limits,q,eta,z)
                def measure(z,grade):
                    u = motion(z)
                    if not grade:
                        return S.D.score(a,sim,c,latch,u)['legal'].astype(bool),None
                    s,tr = S.C.R.trial(a,sim,c,latch,u)
                    targets = np.clip(ref[:5]+np.cumsum(u*m.limits[0,:5],axis=1),*m.limits[1:,:5])
                    measured = tr[:,:,6:11].copy()
                    scores,_ = P.predict('body',models,t['x'],eta,measured,targets)
                    context.update(enc=measured,ref=targets,x=t['x'],eta=eta)
                    return s['legal'].astype(bool),scores
                context = {}
                x,prior = d['x'][k],d['base'][k]
                first,source = mem.choose(x,prior)
                moves,paid,scores = lesson(k,first,prior,measure)
                mem.observe(k,x,moves,paid)
                shifts = np.zeros(2,bool)
                if paid.any():
                    u = motion(moves[np.argmax(paid)])
                    for j,dz in enumerate([-.001,.001]):
                        shifts[j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,u)['legal'][0]
                rows.append(dict(k=k,source=source,moves=moves,paid=paid,shifts=shifts,grade=scores,**context))
            f = ROOT/f'{mode}.npz'
            np.savez_compressed(f,**{name:np.stack([v[name] for v in rows]) for name in rows[0]})
            _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))
            print(mode,sum(int(r['paid'][0]) for r in rows),sum(r['paid'].any() for r in rows),flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

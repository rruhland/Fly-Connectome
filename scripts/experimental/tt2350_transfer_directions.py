"""Match the observed motion of a failed swing to a corrected earlier swing."""
from pathlib import Path
import sys

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from scipy.spatial.distance import cdist
from . import tt2323_feedback_practice as P
from .tt4_transfer_trial import _hash,_read,_write

S,G,B,F = P.S,P.G,P.B,P.F
ROOT = Path('artifacts/tt2350_transfer_directions')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'directions.npz'
MODES = ('body','copy','command','reverse','shuffle','local')
SEED = 23501213


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(G.__file__),Path(B.__file__),Path(F.__file__),G.PLAN,F.PLAN]
    files.extend(F.ROOT/f'part-{j}.{ext}' for j in range(3) for ext in ['npz','json'])
    _write(PLAN,dict(pins={**_read(G.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},
        modes=MODES,seed=SEED,
        method='Use the 14 earlier TT2260 lessons. For each failed stroke in a '
        'lesson with a success, find its nearest legal adjustment in the ten '
        'motor coordinates. For each of the fixed first six TT2314 movements '
        'on the 63 earlier approaches, match public TT2322 measurements to '
        'the closest failure from each of three distinct source lessons. '
        'Apply the corresponding motor differences to the attempted move. '
        'Use requested motion when the observed window is incomplete. '
        'Compare copying the source winner, using commands throughout, '
        'reversing the differences, shuffling them across arrivals within '
        'panel and start column, and random directions with matched norm. '
        'Score each failed start separately and count distinct newly solved '
        'approaches after all six originally failed. Diagnostic repeated '
        'practice only. Test outcomes known, no game credit.',
        gate='Continue if body solves at least two more failed starts than '
        'both reverse and shuffle in each panel at three corrections and '
        'beats copying and local on pooled failed starts with no loss of '
        'paired survival. Count first success and test both 1 mm shifts.'))


def sources(d):
    jobs = [[] for _ in range(S.N)]
    for role in S.ROLES:
        bank = P.Q.J.check(role)
        for i in range(S.N):
            curves = iter(bank['curves'][i])
            def record(delta):
                jobs[i].append(bank['z'][i]+delta)
                return next(curves)
            S.teach(i,record)
    z = np.vstack([np.vstack(v) for v in jobs])
    paid = d['paid'][:len(z)]
    ids = d['k'][:len(z)]
    np.testing.assert_array_equal(ids,np.repeat(np.arange(14),288))
    partner = np.full(len(z),-1)
    for i in range(S.N):
        good = np.flatnonzero((ids==i)&paid)
        bad = np.flatnonzero((ids==i)&~paid)
        if len(good):
            partner[bad] = good[cdist(z[bad],z[good]).argmin(1)]
    return z,partner


def match(d,partner,mode):
    n = len(partner)
    x,ok = G.extract(d,mode)
    train = ok[:n]&(partner>=0)
    scale = np.maximum(x[:n][train].std(0),1.e-6)
    g = x[n:].reshape(63,24,-1)[:,:6].reshape(378,-1)
    mask = ok[n:].reshape(63,24)[:,:6].ravel()
    costs,indices = [],[]
    for i in range(S.N):
        ids = np.flatnonzero((d['k'][:n]==i)&train)
        if len(ids):
            dist = cdist(g/scale,x[ids]/scale,'sqeuclidean')
            costs.append(dist.min(1))
            indices.append(ids[dist.argmin(1)])
    choice = np.argsort(np.array(costs).T,kind='stable')[:,:3]
    near = np.take_along_axis(np.array(indices).T,choice,axis=1)
    return near,mask


def build():
    d = B.load()
    z,partner = sources(d)
    body,valid = match(d,partner,'body')
    cmd,ok = match(d,partner,'command')
    assert ok.all()
    body[~valid] = cmd[~valid]
    assert (partner[body]>=0).all() and (partner[cmd]>=0).all()
    start = np.empty((63,6,10))
    prefixes = ['']*63
    for j in range(3):
        with np.load(F.ROOT/f'part-{j}.npz') as f:
            start[j::3] = f['moves'][:,0,:6]
            prefixes[j::3] = f['prefix'].tolist()
    base = start.reshape(378,1,10)
    delta = z[partner[body]]-z[body]
    shuffled = delta.reshape(63,6,3,10).copy()
    rng = np.random.default_rng(SEED)
    for group in (shuffled[:20],shuffled[20:]):
        group[:] = np.roll(group,len(group)//2,axis=0)
    local = rng.normal(size=delta.shape)
    local *= np.linalg.norm(delta,axis=2,keepdims=True)/np.linalg.norm(local,axis=2,keepdims=True)
    candidates = np.stack([base+delta,z[partner[body]],base+z[partner[cmd]]-z[cmd],
                            base-delta,base+shuffled.reshape(delta.shape),base+local],1)
    return dict(z=z,partner=partner,body=body,cmd=cmd,valid=valid,start=start,prefix=np.array(prefixes),
                moves=candidates.reshape(63,6,len(MODES),3,10))


def prepare():
    design()
    np.savez_compressed(DATA,**build())
    _write(ROOT/'data.json',dict(data=_hash(DATA),plan=_hash(PLAN)))


if __name__=='__main__':
    prepare()

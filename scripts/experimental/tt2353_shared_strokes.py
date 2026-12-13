"""Choose transferable absolute strokes by their performance on other practice inputs."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2352_direction_audit as H
from .tt4_transfer_trial import _hash,_read,_write

D,T = H.D,H.T
S,P = D.S,D.P
ROOT = Path('artifacts/tt2353_shared_strokes')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'earlier.npz'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(H.__file__),H.ROOT/'summary.json',T.PLAN,D.DATA]
    p = _read(T.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(pins=p['pins'],method='TT2352 showed more recoveries by '
        'copying an earlier winning adjustment than by transporting a change. '
        'Test every distinct winning adjustment from TT2310 on each of those '
        '14 previous training arrivals. Exclude a stroke on the approach '
        'that generated it. Greedily add five alternatives to TT2051 by '
        'discounting already covered approaches to one fifth. Give double '
        'weight to wins surviving both height shifts. Also test the single '
        'best cross-approach movement without discounting. No TT2351 or '
        'other later outcomes in selection. Score the same historical 20 '
        'rapid and 43 deep approaches, previously inspected. No fresh scores.',
        gate='Continue practice with at least three new successes pooled by '
        'six attempts and no loss of paired or nominal coverage on either '
        'panel vs TT2312. Continue the one-shot stroke only if more paired '
        'and nominal returns than TT2051 on both panels.'))


def bank():
    d = D.B.load()
    z,_ = D.sources(d)
    idx = np.flatnonzero(d['paid'][:len(z)])
    unique,inv = np.unique(z[idx],axis=0,return_inverse=True)
    own = np.zeros((S.N,len(unique)),bool)
    own[d['k'][idx],inv] = True
    return unique,own


def evaluate(a,m,sim,c,latch,ref,q,eta,z):
    moves = S.P.T.motion(ref,m.limits,q,eta,z)
    paid = S.D.score(a,sim,c,latch,moves)['legal'].astype(bool)
    shifts = np.zeros((len(paid),2),bool)
    if paid.any():
        for j,dz in enumerate((-.001,.001)):
            shifts[paid,j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,moves[paid])['legal']
    return paid,shifts


def train(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    z,own = bank()
    a,m,sim = S.L.setup(slot)
    items = S.cases(m)
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,S.N,3):
            r,c,latch,ref,q,eta,base,*_ = items[i]
            paid,shifts = evaluate(a,m,sim,c,latch,ref,q,eta,np.vstack([base,z]))
            assert paid[1:][own[i]].all()
            rows.append(dict(i=i,prefix=r['prefix'],paid=paid,shifts=shifts))
            print(i,sum(paid),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def select(paid,shifts,own):
    valid = paid.copy()
    valid[:,1:] &= ~own
    bonus = valid*(1+shifts.all(2).astype(int))
    top = int(np.argmax(bonus[:,1:].sum(0)))
    chosen = []
    for _ in range(5):
        weight = .2**valid[:,[0]+[1+j for j in chosen]].sum(1)
        score = weight@bonus[:,1:]
        score[chosen] = -1.
        chosen.append(int(np.argmax(score)))
    return top,chosen


def combine():
    z,own = bank()
    parts = []
    for i in range(3):
        f = ROOT/f'part-{i}.npz'
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as g:
            parts.append(dict(g))
    x = np.argsort(np.concatenate([r['i'] for r in parts]))
    d = {k:np.concatenate([r[k] for r in parts])[x] for k in parts[0]}
    earlier = P.Q.J.check('carry')
    np.testing.assert_array_equal(d['prefix'],earlier['prefix'][:14])
    np.testing.assert_array_equal(d['paid'][:,0],earlier['legal'][:14,0])
    top,chosen = select(d['paid'],d['shifts'],own)
    return dict(**d,z=z,own=own,top=np.array(top),chosen=np.array(chosen))


def save():
    d = combine()
    print(d['chosen'],d['top'])
    np.savez_compressed(BANK,**d)
    _write(BANK.with_suffix('.json'),dict(data=_hash(BANK),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

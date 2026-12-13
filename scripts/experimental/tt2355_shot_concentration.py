"""Do shared strokes cover more distinct practice inputs than expected by chance?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2354_stroke_transfer as V
from .tt4_transfer_trial import _hash,_read,_write

C,D = V.C,V.C.D
ROOT = Path('artifacts/tt2355_shot_concentration')
PLAN = ROOT/'protocol.json'
SEED = 23551213
N = 4096


def design():
    ROOT.mkdir()
    files = [Path(__file__),V.ROOT/'summary.json',V.PLAN,V.DATA,C.BANK,D.DATA]
    _write(PLAN,dict(pins=C.S.W.T.G.B.A.pins(files),seed=SEED,repeats=N,
        method='Descriptive follow-up after seeing training coverage and '
        'transfer. Within each training arrival, keep the excluded donors, '
        'total wins and number surviving both shifts. Shuffle identities of '
        'all other strokes independently per arrival. Recalculate the maximum '
        'number of supporting arrivals per stroke, paired support and weighted '
        'top score, and number with three wins. Report the fraction of draws '
        'at or above actual. Related movements violate exchangeability. '
        'This is a reference distribution, no inferential significance claim. '
        'Also remove any exact repeats of the six initial strokes when '
        'counting TT2352 recoveries.'))


def totals(a):
    wins = (a>0).sum(1)
    return np.stack([wins.max(1), (a==2).sum(1).max(1),a.sum(1).max(1),
                    (wins>=3).sum(1)],axis=1)


def report():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    with np.load(C.BANK) as f:
        valid = ~f['own']
        paid = valid&f['paid'][:,1:]
        pair = paid&f['shifts'][:,1:].all(2)
    a = paid.astype(np.int8)+pair
    observed = totals(a[None])[0]
    rng = np.random.default_rng(SEED)
    blocks = []
    for _ in range(N//64):
        sim = np.zeros((64,*a.shape),dtype=np.int8)
        for j,ok in enumerate(valid):
            sim[:,j,ok] = rng.permuted(np.broadcast_to(a[j,ok],(64,ok.sum())),axis=1)
        blocks.append(totals(sim))
    draws = np.concatenate(blocks)
    metrics = {}
    for i,key in enumerate(('max','paired_max','weighted_max','at_least_three')):
        metrics[key] = dict(observed=int(observed[i]),median=float(np.median(draws[:,i])),
            at_least=int((draws[:,i]>=observed[i]).sum()))
    z,d,_ = C.H.load()
    y = d['win'][:,6:].reshape(63,6,6,3)&~d['win'][:,:6,None,None]
    diff = z['moves'][:,:,:,:,None,:]-z['start'][:,None,None,None,:,:]
    repeat = (abs(diff)<1.e-10).all(-1).any(-1)
    fresh = (y&~repeat).any(3).sum(1)
    return dict(plan=_hash(PLAN),metrics=metrics,counts=paid.sum(1).tolist(),
                paired=pair.sum(1).tolist(),repeats=repeat.sum((0,1,3)).tolist(),
                distinct=[fresh[:20].sum(0).tolist(),fresh[20:].sum(0).tolist()])


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)

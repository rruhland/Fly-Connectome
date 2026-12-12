"""Separate availability, selection, and memorization on TT1931 historical trials."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np

from . import tt1931_phase_transfer as T
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1932_phase_audit')
ROLES = ['prior','global','local_regression','conditional','shuffled','reverse']


class Stroke:
    """The direct controller sees the earlier reward table and public movement memory only."""

    def __init__(self,keys,legal,bank):
        assert len(keys)==len(legal)==T.N
        self.keys = keys.copy()
        self.reward = legal[:,1:].astype(float)-(~legal[:,1:]&legal[:,:1])
        self.faults = 1.-legal[:,0]
        self.bank = {k:bank[k] for k in ('key','path')}
        self.offsets = T.proposals()

    def index(self,cue):
        weight = np.exp(-np.sum((self.keys[:,:6]-cue[:6])**2,axis=1)/3.)
        if weight@self.faults<=.5*weight.sum():
            return 0
        return int(np.argmax(weight@self.reward))+1

    def issue(self,ticks,limits):
        cue,side,eta,paths = T.curves(ticks[:7],self.bank)
        idx = self.index(cue)
        if not idx:
            return None
        return T.drive(ticks[6],limits,side,eta,paths[0],self.offsets[idx-1])[0]


def matched(keys,y):
    """Keep the intervention set identical across all choices."""
    n = T.N
    rows = []
    for x in keys[n:]:
        g,j,h,use = T.choose(keys[:n],y[:n],x)
        rev = 0 if not j else (j+63)%128+1
        rows.append([0,g+1,1,j+1,h+1,rev+1] if use else [0]*6)
    idx = np.array(rows)
    outcomes = y[n:][np.arange(len(idx))[:,None],idx]
    return idx,outcomes


def support(y):
    """Fraction of teaching choices that recover each miss, excluding zero correction."""
    counts = y[~y[:,0],2:].sum(1)
    return dict(faults=len(counts),counts=counts.tolist(),rescued=int(sum(counts>0)),
                at_least_10_percent=int(sum(counts>=13)),at_least_half=int(sum(counts>=64)),
                median=float(np.median(counts)),max=int(counts.max()))


def audit(keys,y,rows):
    idx,out = matched(keys,y)
    ref = np.array([r['paid'] for r in rows[T.N:]])
    assert np.array_equal(out[:,3],ref[:,-1])
    # Change only the mapping between contexts and empirical action returns.
    # Use the original warning on all 1024 draws, keeping lost wins in the count.
    delta = keys[T.N:,None,:6]-keys[None,:T.N,:6]
    w = np.exp(-(delta**2).sum(2)/3.)
    train = y[:T.N]
    payoff = train[:,1:].astype(float)-(~train[:,1:]&train[:,:1])
    rng = np.random.default_rng(19321212)
    totals = []
    active = idx[:,1]>0
    test = y[T.N:]
    for _ in range(1024):
        choice = np.argmax(w@rng.permutation(payoff),axis=1)+1
        totals.append(int(test[np.arange(len(test)),choice*active].sum()))
    return dict(uses=int(sum(active)),score=T.stats(out),earlier=support(train),later=support(test),
        shuffled_quantiles=np.percentile(totals,[5,50,95]).tolist(),
        shuffled_ge=int(sum(np.array(totals)>=out[:,3].sum())),
        picks=idx.tolist(),global_train=int(train[:,idx[active,1][0]].sum()) if active.any() else None)


def run():
    f = T.ROOT/'results.npz'
    s = T.ROOT/'summary.json'
    summary = _read(s)
    assert summary['protocol']==_hash(T.PLAN) and summary['data']==_hash(f)
    with np.load(f) as z:
        result = audit(z['keys'],z['legal'],summary['rows'])
        with np.load(T.B.BANK) as bank:
            controller = Stroke(z['keys'][:T.N],z['legal'][:T.N],bank)
        assert [controller.index(q) for q in z['keys'][T.N:]]==[r[3] for r in result['picks']]
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins=T.B.A.pins([Path(__file__),s,f,T.PLAN]),
        roles=ROLES,method='Compare fixed, local, conditional and shuffled actions using the '
        'same warning in every case. Count baseline losses solvable at different frequencies '
        'within the offset bank. Only the first 46 inform selection. Exploratory audit.',
        **result))
    print({k:v for k,v in result.items() if k!='picks'})


if __name__=='__main__':
    run()

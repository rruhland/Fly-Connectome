"""Learn context-dependent awards from earlier paired physical practice."""
from pathlib import Path
import sys
import numpy as np
from . import tt1500_cross_arrivals as T
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1501_paired_policy')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','paired','stable','global','shuffled','greedy']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.LIB,T.R.B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='Each movement is a direct action. Exclude the query launch ID '
        'and release fingerprint from source demonstrations and practice rows. Read '
        'the difference from ordinary awards using the TT1453 public feature and '
        'Gaussian weights. Require at least two observed gains, then subtract '
        'one standard error of paired gain under weighted independent awards, '
        'using a floor of one half for its numerator. Keep the ordinary policy '
        'when no positive estimate remains. Width is the distance to the eighth '
        'closest training observation divided by two, floored at one unit. '
        'Controls require TT1478 stability, ignore context, permute movement '
        'awards within each observation or omit the penalty. All hit and native '
        'data withheld. Historical folds. Prior confirmed wins can be used to '
        'protect earlier skills. TT1500 cross scores uninspected at design.',
        gate='Require >=5 net extra awards over 72 arrivals, <=4 displaced wins, '
        'no decline on either wing, beat the global and shuffled controls and '
        'gain at least two on the 36 mixed and recent approaches. If unmet, '
        'stop direct choice among frozen target sequences.'))


def choose(query,features,y,stable):
    delta = np.asarray(y[:,1:],float)-y[:,:1]
    distance = np.linalg.norm(query-features,axis=1)
    sigma = max(1.,np.sort(distance)[7]/2.)
    w = np.exp(-.5*(distance/sigma)**2)
    def lower(weights,d,mask):
        value = weights@d-np.sqrt(.25+(weights**2)@(d**2))
        return int(np.r_[0.,np.where(mask&((d>0).sum(0)>=2),value,-np.inf)].argmax())
    rng = np.random.default_rng(15011212)
    fake = np.stack([rng.permutation(q) for q in delta])
    return [0,lower(w,delta,True),lower(w,delta,stable),lower(np.ones(len(w)),delta,True),
            lower(w,fake,True),int(np.r_[0.,w@delta].argmax())]


def evaluate(rows,demos,legal):
    x = np.array([r['feature'] for r in rows])
    y = np.c_[[r['paid'] for r in rows],np.array(legal,dtype=bool)]
    stable = np.array([d['retained']>=10 for d in demos])
    picks = []
    for i,r in enumerate(rows):
        held = np.array([T.exclude(r,t) for t in rows])
        ok = np.array([not held[d['source']] for d in demos])
        indices = np.r_[0,np.flatnonzero(ok)+1]
        choices = choose(x[i],x[~held],y[~held][:,indices],stable[ok])
        picks.append(indices[choices].tolist())
    v = np.take_along_axis(y,np.array(picks),axis=1)
    stats = {}
    for name in ('all','left','right','earlier','mixed','recent'):
        z = v[[name in ('all',r['group'],r['family']) for r in rows]]
        stats[name] = dict(legal=z.sum(0).tolist(),n=len(z),
            saved=(z&~z[:,:1]).sum(0).tolist(),lost=(~z&z[:,:1]).sum(0).tolist())
    total = stats['all']['legal']
    def gain(g):
        a = stats[g]['legal']
        return a[1]-a[0]
    ok = (gain('all')>=5 and stats['all']['lost'][1]<=4 and min(gain('left'),gain('right'))>=0
          and total[1]>max(total[3:5]) and gain('mixed')+gain('recent')>=2)
    return dict(stats=stats,picks=picks,passed=ok)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    src = T.ROOT/'summary.json'
    s = _read(src)
    assert s['protocol']==_hash(T.PLAN)
    out = evaluate(_read(T.R.B.ROOT/'summary.json')['rows'],_read(T.PLAN)['demos'],s['legal'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),source=_hash(src),**out))
    print(ROLES,out['stats'],out['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]]()

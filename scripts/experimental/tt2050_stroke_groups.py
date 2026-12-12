"""Does shared success in practice make stroke selection more reliable?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2046_phase_margin as F
from .tt4_transfer_trial import _hash,_read,_write

R,A,W = F.R,F.R.A,F.R.W
ROOT = Path('artifacts/tt2050_stroke_groups')
PLAN = ROOT/'protocol.json'
MODES = ('online','frozen','wins','losses','local','random','cold','shuffled','existing','prior')


def design():
    ROOT.mkdir()
    paths = A.paths()+[Path(__file__),Path(R.__file__),R.BANK,Path(F.__file__),
        Path(W.M.__file__),W.M.PLAN,A.ROOT/'summary.json']
    paths += [F.ROOT/'prior'/f for f in ('summary.json','effects.npz','effects.json')]
    paths += [Path(r['f']) for r in _read(F.ROOT/'prior/summary.json')['rows']]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),modes=MODES,
        method='Start with the TT2044 practice block. Learn overlapping groups '
        'of five alternatives by shared successes. Shrink the paired reward '
        'estimate 35 percent toward the group mean. A chosen outcome supplies '
        'a local residual shared only through overlapping groups. Compare with '
        'the ungrouped local learner, a random grouping, frozen, cold, shuffled '
        'practice and TT2044 on the same paths. 87 plus 24 TT1850 followed by '
        '31 TT2044 prior approaches in archived order. No resets between sets. '
        'All are previously examined. Assess 204 practice rows separately.',
        gate='On 133 practice require at least three more than existing across '
        '142 with no regression on the main 87, no more displacements overall, '
        'beat local and random, at least tie frozen and beat cold and shuffled. '
        'Only count online benefit for a strict gain over frozen.'))


def load():
    rows,x,y,n = A.load()
    F.report('prior')
    more = _read(F.ROOT/'prior/summary.json')['rows']
    assert {r['launch'] for r in rows}.isdisjoint(r['launch'] for r in more)
    q = []
    for r in more:
        p = F.D.read(Path(r['f']))['points'][r['point']]
        assert r['program']==0
        q.append(W.key(p['windows'][r['leg']]['ticks'][:1],None,0))
    with np.load(F.ROOT/'prior/effects.npz') as d:
        z = d['y'][:,:62]
    return rows+more,np.vstack((x,q)),np.vstack((y,z)),n


def groups(y):
    # Cosine on successes with two pseudo-observations unique to each action.
    z = y[:,1:].astype(float)
    k = z.T@z+2*np.eye(z.shape[1])
    k /= np.sqrt(np.outer(k.diagonal(),k.diagonal()))
    ids = np.argsort(-k,axis=1,kind='stable')[:,:5]
    g = np.eye(len(k)+1)
    for i,row in enumerate(ids):
        good = row[k[i,row]>0]
        g[i+1,i+1] = 0
        g[i+1,1+good] = 1./len(good)
    return g


class Credit(R.Credit):
    def __init__(self,x,y,mode):
        if mode=='shuffled':
            y = np.random.default_rng(20501212).permutation(y)
        super().__init__(x,y,mode)
        g = groups(y) if mode not in ('cold','local') else np.eye(y.shape[1])
        if mode=='random':
            p = np.r_[0,np.random.default_rng(20501212).permutation(np.arange(1,len(g)))]
            g = g[np.ix_(p,p)]
        smooth = .65*np.eye(len(g))+.35*g
        self.base = smooth@self.base
        self.coef = self.coef@smooth.T
        k = smooth@smooth.T
        self.share = k/np.sqrt(np.outer(k.diagonal(),k.diagonal()))

    def predict(self,q):
        v = self.base+(self.kernel(q[None],self.x)@self.coef)[0]
        if self.memory:
            x,k,z = map(np.array,zip(*self.memory))
            weights = self.kernel(q[None],x)[0]**4
            # Keep one full example of prior mass for isolated residuals.
            w = weights[:,None]*self.share[k]
            v += (z@w)/(1+w.sum(0))
        return v


def trial(actor,x,y):
    actions,best = [],[]
    for q,label in zip(x,y,strict=True):
        k,b = actor.choose(q)
        actions.append(k)
        best.append(b)
        actor.feedback(q,k,label[k])
    results = {name:A.grade(y[s],actions[s],best[s]) for name,s in [
        ('main',slice(87)),('extra',slice(87,111)),('recent',slice(111,None)),('all',slice(None))]}
    return dict(results,actions=actions,best=best)


def report():
    rows,x,y,n = load()
    results = {}
    for size in (133,n):
        block = {}
        for mode in MODES:
            if mode=='existing':
                m = R.Credit(x[:size],y[:size],'online')
            else:
                m = Credit(x[:size],y[:size],mode)
            block[mode] = trial(m,x[n:],y[n:])
        results[str(size)] = block
    b = results['133']
    assert b['existing']['actions'][:111]==_read(A.ROOT/'summary.json')['results']['old']['all']['actions']
    a = b['online']['all']
    passed = (a['total']>=b['existing']['all']['total']+3 and a['lost']<=b['existing']['all']['lost']
        and b['online']['main']['total']>=b['existing']['main']['total']
        and a['total']>=b['frozen']['all']['total']
        and all(a['total']>b[k]['all']['total'] for k in ('local','random','cold','shuffled')))
    return dict(protocol=_hash(PLAN),results=results,passed=passed)


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['passed'])
    for size,b in s['results'].items():
        for k,v in b.items():
            print(size,k,*[v[t]['total'] for t in ('main','extra','recent')],v['all'])

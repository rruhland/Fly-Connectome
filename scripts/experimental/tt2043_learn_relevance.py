"""Learn optical and joint relevance by predicting reward on omitted launches."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.special import softmax
from . import tt2042_more_examples as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2043_learn_relevance')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(A.__file__),Path(A.S.__file__),A.E.PLAN,A.ROOT/'summary.json']
    _write(PLAN,dict(pins=A.W.T.G.B.A.pins(paths),
        method='Learn per-feature scales for TT1951 using only the practice panel. '
        'Eight folds grouped by launch. Score each omitted example by expected '
        'legal return over a smooth distribution on movements with extra cost '
        'for replacing a winning default. Penalize large changes. Optimize via '
        'six generations of 20 antithetic proposals. No gradients. Freeze scales '
        'before the later 87 and TT1823. Compare training with permuted outcomes, '
        'no scale learning, and update controls. Include all practice failures.',
        gate='Require three additional awards across 111 vs TT2042 expanded online, '
        'no decline on either cohort, better than permuted metric, at most four '
        'displacements, more than cold, shuffled and ordinary and at least tied frozen.'))


def objective(x,y,groups):
    folds = np.unique(groups,return_inverse=True)[1]%8
    delta = ((x[:,None]-x[None])**2/18.).reshape(-1,x.shape[1])
    eps = .35*np.eye(len(x))
    parts = []
    for j in range(8):
        test = folds==j
        base = (y[~test].sum(0)+.5)/((~test).sum()+1)
        parts.append((test,base,y[~test]-base))
    def score(logweight):
        k = np.exp(-(delta@np.exp(2*logweight))).reshape(eps.shape)
        values = np.empty(y.shape)
        for test,base,residual in parts:
            w = np.linalg.solve((k+eps)[np.ix_(~test,~test)],residual)
            values[test] = base+k[np.ix_(test,~test)]@w
        values[:,0] += .05
        win = (softmax(values/.085,axis=1)*y).sum(1)
        return float(np.mean(win-(1-win)*y[:,0])-.012*np.mean(logweight**2))
    return score


def fit(x,y,groups):
    score = objective(x,y,groups)
    rng = np.random.default_rng(20431212)
    mu = np.zeros(x.shape[1])
    best = mu.copy()
    sd = np.full(len(mu),.5)
    history = [score(mu)]
    for j in range(6):
        z = rng.normal(size=(10,len(mu)))
        draws = np.vstack([best,np.clip(mu+np.vstack([z,-z])*sd,-1.6,1.6)])
        values = np.array([score(t) for t in draws])
        elite = draws[np.argsort(-values)[:5]]
        best = elite[0]
        mu = elite.mean(0)
        sd = .35*sd+.65*np.maximum(.1,elite.std(0))
        history.append(float(values.max()))
    return np.exp(best),history


def report():
    rows,x,y,n = A.load()
    groups = np.array([r['launch'] for r in rows[:n]])
    a = _read(A.ROOT/'summary.json')['results']['expanded']['online']
    out = {}
    for k,label in [('learned',y[:n]),('permuted',np.random.default_rng(20431212).permutation(y[:n]))]:
        scale,history = fit(x[:n],label,groups)
        z = x*scale
        modes = A.S.MODES if k=='learned' else ['online']
        metrics = {m:A.evaluate(A.S.Credit(z[:n],y[:n],m),z,y,n) for m in modes}
        out[k] = dict(scale=scale.tolist(),history=history,metrics=metrics)
    v = out['learned']['metrics']
    b = v['online']
    total = b['all']['total']
    passed = total>=a['all']['total']+3 and all(b[k]['total']>=a[k]['total'] for k in ('main','extra')) and (
        total>out['permuted']['metrics']['online']['all']['total'] and b['all']['lost']<=4
        and total>=v['frozen']['all']['total'] and total>max(v[k]['all']['total'] for k in ('prior','cold','shuffled')))
    return dict(plan=_hash(PLAN),results=out,passed=passed)


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['passed'])
    for k,v in s['results'].items():
        print(k,np.round(v['scale'],2),v['history'])
        for mode,r in v['metrics'].items():
            print(mode,r['main']['total'],r['extra']['total'],r['all'])

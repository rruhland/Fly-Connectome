"""Learn how a selected award should affect a later choice on another launch."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2054_live_policy as F
from .tt4_transfer_trial import _hash,_read,_write

G,S = F.G,F.S
ROOT = Path('artifacts/tt2072_credit_transfer')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'transfer.npz'
MODES = ['online','frozen','original','wins','losses','permuted','cold','ordinary','rise']
SEED = 20721212


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (F,G,S,F.R,F.L.S)]+[Path(__file__),
        S.DATA,S.ROOT/'summary.json',G.PLAN,G.ROOT/'summary.json',F.BANK]
    _write(PLAN,dict(pins=F.W.T.G.B.A.pins(paths),modes=MODES,seed=SEED,
        method='Learn an update shared across 61 earlier decisions between '
        'TT994 and one fixed movement. Hold out whole launch groups. Use '
        '26 overlapping practice splits of 204 earlier arrivals, 71 in the '
        'initial paired readout where possible. Form prefixes of up to 32 '
        'other arrivals with only the chosen outcome. Estimate how local award '
        'residuals predict a later error in both scores by ridge regression. '
        'Separate channels for wins and losses of each action. Apply that '
        'transfer to a different action, TT2051. Keep TT2054 base scores and '
        'decision rule. Hold memory across the same 142 later archived approaches. '
        'Compare permuting feedback assignments during practice only. No use '
        'of held-out unchosen outcomes by player. Diagnostic control for '
        'transferring from a different movement, all recorded shots studied.',
        gate='Require at least two more than frozen, beat original TT2054 '
        'online and permuted, no more displacements than original. Stop otherwise.'))


def features(delta,residual,reward,action):
    # residual, reward and action have shape (past observations, tasks).
    # The kernels share a single dictionary of context distances across tasks.
    optics = np.square(delta[:,:6]).sum(1)
    arm = np.square(delta[:,6:]).sum(1)
    w = np.exp(-np.stack([(optics+arm)/18.,(optics+arm)/4.,
                          optics/4.,arm/1.5,optics/9.+arm/.75]))
    channels = np.stack([residual*((2*action+reward)==j) for j in range(4)],axis=-1)
    coeff = w/(1+w.sum(1,keepdims=True))
    return np.einsum('sm,mtc->tsc',coeff,channels).reshape(residual.shape[1],-1)


def train(rows,x,y):
    rng = np.random.default_rng(SEED)
    groups = np.array([r['launch'] for r in rows])
    zs,targets,shuffle = [],[],[]
    k = np.arange(1,y.shape[1])
    for j in range(26):
        ids = rng.permutation(np.unique(groups))
        edges = np.cumsum([np.count_nonzero(groups==i) for i in ids])
        base = np.isin(groups,ids[:np.argmin(abs(edges-71))+1])
        held = rng.permutation(np.where(~base)[0])
        prior = F.R.Credit(x[base],y[base],'frozen')
        v = prior.base+prior.kernel(x[held],x[base])@prior.coef
        choose = (v[:,1:]>np.maximum(.35,v[:,:1]+.05)).astype(int)
        action = choose*k
        reward = y[held[:,None],action].astype(int)
        residual = reward-np.take_along_axis(v,action,1)
        for pos,i in enumerate(held):
            past = np.flatnonzero(groups[held[:pos]]!=groups[i])[-32:]
            if len(past)==0:
                continue
            d = x[held[past]]-x[i]
            zs.append(features(d,residual[past],reward[past],choose[past]))
            perm = rng.permutation(past)
            shuffle.append(features(d,residual[perm],reward[perm],choose[perm]))
            err = y[i]-v[pos]
            targets.append(np.column_stack([np.full(len(k),err[0]),err[1:]]))
    t = np.vstack(targets)
    def fit(z):
        a = np.vstack(z)
        return np.linalg.solve(a.T@a+len(t)*.001*np.eye(a.shape[1]),a.T@t)
    return fit(zs),fit(shuffle)


class Credit(F.R.Credit):
    def __init__(self,x,y,mode,beta):
        super().__init__(x,y,mode)
        self.beta = beta

    def predict(self,q):
        v = self.base+(self.kernel(q[None],self.x)@self.coef)[0]
        if self.memory:
            points,k,z = map(np.array,zip(*self.memory[-32:]))
            pred = self.base+self.kernel(points,self.x)@self.coef
            y = np.rint(z+pred[np.arange(len(k)),k]).astype(int)
            phi = features(points-q,z[:,None],y[:,None],k[:,None])
            v += (phi@self.beta)[0]
        return v


def evaluate(x,y,models):
    with np.load(F.BANK) as f:
        q,bank = f['x'],f['y']
    results = {}
    for name in MODES:
        if name in ('original','cold','frozen'):
            actor = F.R.Credit(q,bank,'online' if name=='original' else name)
        else:
            actor = Credit(q,bank,name,models[int(name=='permuted')])
        actions = []
        for t,r in zip(x,y,strict=True):
            k = {'ordinary':0,'rise':1}.get(name)
            if k is None:
                k,_ = actor.choose(t)
                actor.feedback(t,k,r[k])
            actions.append(k)
        grades = {label:G.A.grade(y[s],actions[s],actions[s]) for label,s in [
            ('main',slice(87)),('extra',slice(87,111)),('last',slice(111,None)),('all',slice(None))]}
        results[name] = dict(actions=actions,**grades)
    return results


def task():
    rows,x,y,n = G.load()
    with np.load(S.DATA) as f:
        test = np.column_stack([y[n:,0],f['legal'][:,3]]).astype(bool)
    return rows[:n],x[:n],y[:n],x[n:],test


def report():
    _,_,_,x,y = task()
    with np.load(DATA) as f:
        results = evaluate(x,y,f['models'])
    a,b,c = (results[k]['all'] for k in MODES[:3])
    return dict(plan=_hash(PLAN),data=_hash(DATA),results=results,
        passed=a['total']>=b['total']+2 and a['total']>max(c['total'],results['permuted']['all']['total'])
        and a['lost']<=c['lost'])


if __name__=='__main__':
    design()
    np.savez_compressed(DATA,models=train(*task()[:3]))
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['passed'])
    for k,v in s['results'].items():
        print(k,v['all'],[v[h]['total'] for h in ('main','extra','last')])

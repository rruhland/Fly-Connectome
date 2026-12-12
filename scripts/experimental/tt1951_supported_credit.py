"""Is a prior failure useful evidence for switching if every movement failed?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1950_stroke_windows as W
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1951_supported_credit')
PLAN = ROOT/'protocol.json'
MODES = ('online','frozen','cold','all','shuffled','wins','losses','prior')


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(W.__file__),W.PLAN]
    for j in range(3):
        paths.extend([W.ROOT/f'part-{j}.json',W.ROOT/f'part-{j}.npz'])
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),modes=MODES,
        method='Learn relative values on the 133 early TT1950 cases with some '
        'successful action. Remove practice rows with zero wins to avoid treating '
        'a shared failure as evidence for switching. Fit a kernel ridge model '
        'with a learned reward covariance. Condition subsequent decisions on '
        'the chosen award alone by Gaussian conditioning. Require advantage '
        '> .05 and score > .35. Compare with frozen, all practice rows, shuffled '
        'practice outcomes, cold with zero examples, and updates restricted by '
        'reward sign. Test both onset and +6 independently on the same 55 '
        'later arrivals. Previously studied archived trials. Aggregate action '
        'counts inspected, no policy screening on these scores.',
        gate='For either clock require at least two net gains and at most one '
        'loss vs prior, no loss vs frozen, beat cold and shuffled. Separately '
        'require a gain vs all to credit filtering and vs frozen for online.'))


class Credit:
    def __init__(self,x,y,mode):
        self.mode = mode
        self.width = 3. if x.shape[1]==11 else 4.
        if mode=='shuffled':
            y = np.random.default_rng(19511212).permutation(y)
        mask = y.any(1) if mode!='all' else np.ones(len(y),bool)
        if mode=='cold':
            mask[:] = False
        self.x = x[mask]
        y = y[mask].astype(float)
        self.base = (y.sum(0)+.5)/(len(y)+1)
        self.inv = np.linalg.inv(self.kernel(self.x,self.x)+.35*np.eye(len(y)))
        self.coef = self.inv@(y-self.base)
        cov = (y-self.base).T@(y-self.base)+np.eye(len(self.base))*2.
        self.share = cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal()))
        self.memory = []

    def kernel(self,a,b):
        return np.exp(-np.sum((a[:,None]-b[None])**2,axis=2)/(2*self.width**2))

    def predict(self,q):
        k = self.kernel(q[None],self.x)
        value = self.base+(k@self.coef)[0]
        if self.memory:
            context,action,residual = map(np.array,zip(*self.memory))
            h = self.kernel(context,self.x)
            # Covariance left after conditioning on the paired practice trials.
            gram = (self.kernel(context,context)-h@self.inv@h.T)*self.share[np.ix_(action,action)]
            cross = (self.kernel(q[None],context)-k@self.inv@h.T)[0]
            weight = np.linalg.solve(gram+.35*np.eye(len(context)),residual)
            value += (cross*weight)@self.share[action]
        return value

    def choose(self,q):
        v = self.predict(q)
        k = int(np.argmax(v[1:]))+1
        return (k if self.mode!='prior' and v[k]>max(.35,v[0]+.05) else 0),k

    def feedback(self,q,k,win):
        if self.mode in ('frozen','prior') or self.mode==('losses' if win else 'wins'):
            return
        initial = self.base+(self.kernel(q[None],self.x)@self.coef)[0]
        self.memory.append((q,k,float(win)-initial[k]))


def evaluate(x,y,mode,n):
    model = Credit(x[:n],y[:n],mode)
    choices,best = [],[]
    for q,reward in zip(x[n:],y[n:],strict=True):
        action,candidate = model.choose(q)
        choices.append(action)
        best.append(candidate)
        model.feedback(q,action,reward[action])
    w = y[n:]
    i = np.arange(len(w))
    legal = w[i,choices]
    return dict(actions=choices,best=best,changes=int(np.count_nonzero(choices)),
                paid=int(legal.sum()),saved=int((legal&~w[:,0]).sum()),
                lost=int((~legal&w[:,0]).sum()),available=int((w.any(1)&~w[:,0]).sum()),
                ranked=int((w[i,best]&~w[:,0]).sum()))


def report():
    _,data = W.load()
    results = {}
    for i,k in enumerate(('onset','moving')):
        x,y = data[k],data['legal'][:,i].astype(bool)
        s = {mode:evaluate(x,y,mode,W.N) for mode in MODES}
        a = s['online']
        results[k] = dict(modes=s,rows=int(y[:W.N].any(1).sum()),
            passed=a['saved']-a['lost']>=2 and a['lost']<=1 and a['paid']>=s['frozen']['paid']
                   and a['paid']>max(s[m]['paid'] for m in ('cold','shuffled')))
    return dict(protocol=_hash(PLAN),results=results)


def run():
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['results'].items():
        print(k,v['passed'],v['rows'])
        for m,a in v['modes'].items():
            print(m,{b:c for b,c in a.items() if b not in ('actions','best')})


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        globals()[cmd]()

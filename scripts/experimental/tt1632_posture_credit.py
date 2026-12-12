"""Action-specific legal readout and incremental updates from one award at a time."""
from pathlib import Path
import sys
import numpy as np

from . import tt1631_posture_practice as T
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1632_posture_credit')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','frozen','online','no_sharing','shuffled','cold']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='After observing TT1631 failure on TT1543, replace the alert '
        'with a kernel ridge estimate of the legal outcome of each posture. Share credit '
        'across similar offsets. Give the incumbent separate credit. Update the score '
        'using only the previous chosen award. Compare fixed, no sharing, shuffled '
        'training outcomes and cold prior. Keep the incumbent within .05 of the best. '
        'Learn on TT1430 then separately add TT1540 before TT1543. No target-panel '
        'tuning. Historical reuse. No game continuation.',
        gate='Require two net gains on each panel for online with no more than one '
        'displaced win each, beating frozen and shuffled in aggregate.'))


def features(r):
    # Only joint and optical readings up to +6 and the public ridge target.
    g = T.A.A.fold(r['goal'],r['sign'],_read(T.E.PLAN)['center'])
    return np.r_[r['early'],g/[.25,.15,.16,.23,.25]]


def kernel(x,z):
    return np.exp(-.5*np.sum(((x[:,None]-z[None])/4.)**2,axis=2))


class Memory:
    def __init__(self,train,trims,mode):
        self.mode = mode
        self.scale = np.array(trims)/[.12,.08,.15,.22,.16]
        self.action = np.eye(1+len(trims))
        if mode!='no_sharing':
            self.action[1:,1:] = kernel(3*self.scale,3*self.scale)
        self.bias = np.r_[.5,np.full(len(trims),.18)]
        self.x = np.array([features(r) for r in train])
        y = np.array([r['legal'] for r in train],float)
        if mode=='shuffled':
            y = np.random.default_rng(16321212).permutation(y)
        self.past = []
        self.w = np.zeros_like(y)
        if mode!='cold':
            # Diagonalize the two small kernels separately.
            v,U = np.linalg.eigh(kernel(self.x,self.x))
            d,V = np.linalg.eigh(self.action)
            self.w = U@((U.T@(y-self.bias)@V)*(d/(v[:,None]*d+.4)))@V.T

    def predict(self,x):
        values = self.bias+kernel(x[None],self.x)[0]@self.w
        for z,i,residual in self.past:
            values += .5*residual*self.action[i]*kernel(x[None],z[None])[0,0]
        return values

    def update(self,x,i,score,paid):
        if self.mode!='frozen':
            self.past.append((x,i,float(paid)-score))


def panel(train,test,trims):
    for key in ('launch','release'):
        assert {r[key] for r in train}.isdisjoint(t[key] for t in test)
    models = [Memory(train,trims,s) for s in ROLES[1:]]
    records = []
    for t in test:
        x = features(t)
        idx = [0]
        for model in models:
            scores = model.predict(x)
            i = int(scores.argmax()) if scores.max()>scores[0]+.05 else 0
            model.update(x,i,scores[i],t['legal'][i])
            idx.append(i)
        records.append(dict(prefix=t['prefix'],picks=idx,legal=[t['legal'][j] for j in idx]))
    return dict(records=records,stats=T.E.stats(records))


def report(rows):
    trims = _read(T.PLAN)['trims']
    a = panel(rows[:82],rows[82:122],trims)
    b = panel(rows[:122],rows[122:],trims)
    y = np.array([r['stats']['legal'] for r in (a,b)])
    ok = all(y[:,2]>=y[:,0]+2) and max(r['stats']['lost'][2] for r in (a,b))<=1
    total = y.sum(0)
    return dict(earlier=a,later=b,passed=bool(ok and total[2]>max(total[1],total[4])))


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    result = report(_read(T.ROOT/'summary.json')['rows'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),result=result))
    print(result['earlier']['stats'],result['later']['stats'],result['passed'])


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()

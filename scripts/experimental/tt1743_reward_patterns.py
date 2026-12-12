"""Remember which changes succeed together and revise case weights from chosen rewards."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1741_servo_practice as S, tt1602_transfer_values as V
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1743_reward_patterns')
PLAN = ROOT/'protocol.json'
MODES = ['prior','online','frozen','cold','shuffled','wins','losses','ridge','common']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(S.__file__),Path(V.__file__),S.PLAN,S.DATA,
             S.ROOT/'summary.json',S.ROOT.parent/'tt1742_refresh_audit/summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        modes=MODES,method='After inspecting TT1741 aggregate and changes, estimate '
        'the distribution over whole reward vectors from paired practice. Sample '
        'unit is one historical approach. Weight by optical snapshot with blade lag '
        'and discount repeated training launches. Each chosen award or mistake '
        'increases the weight of compatible training outcomes on similar earlier '
        'contexts. Choose by gain over prior minus half a standard error. Cold has '
        'independent Beta counts for each option. Compare TT1602 ridge, unconditional '
        'train-best, shuffled, wins alone and losses alone. Historical isolated '
        'arrivals, 46 earlier and 39 later. No later outcomes at selection.',
        gate='On later 39, require at least three net, no more than one displaced '
        'win, beat cold, shuffled and frozen, no drop after first changed shot '
        'per launch and check mode differences. Development only.'))


class Patterns:
    def __init__(self,x,y,launch,mode):
        self.mode = mode
        self.x = x
        self.y = y if mode!='shuffled' else np.random.default_rng(17431212).permutation(y)
        self.offset = -np.log((launch[:,None]==launch).sum(1))
        self.best = int(np.argmax(y.sum(0)-(y[:,:1]&~y).sum(0)))
        self.counts = np.ones((y.shape[1],2))
        self.past = []

    def choose(self,q):
        if self.mode=='prior':
            return 0
        if self.mode=='common':
            return self.best
        if self.mode=='cold':
            return int((self.counts[:,1]/self.counts.sum(1)).argmax())
        logits = self.offset-np.sum((self.x-q)**2,axis=1)/8.
        # Each earlier chosen outcome contributes a local likelihood ratio of
        # up to 3:1 between cases agreeing and disagreeing with that observation.
        for u,k,b in self.past:
            logits = logits+np.log(3.)*np.exp(-np.sum((u-q)**2)/8.)*(self.y[:,k]==b)
        w = np.exp(logits-logits.max())
        gain = self.y.astype(float)-self.y[:,:1]
        utility = w@gain-.5*np.sqrt(w**2@(gain**2))
        return int(utility.argmax())

    def feedback(self,q,k,b):
        self.counts[k,int(b)] += 1
        if self.mode in ('prior','common','cold','frozen'):
            return
        if (self.mode=='wins' and not b) or (self.mode=='losses' and b):
            return
        self.past.append((q,k,b))


def compare(rows,y,truncate=False):
    x = np.array([r['snapshot'] for r in rows])
    ids = np.array([r['launch'] for r in rows])
    out = []
    models = [V.Values(2*x[:46],y[:46].astype(float),'online') if k=='ridge' else
              Patterns(x[:46],y[:46],ids[:46],k) for k in MODES]
    skipped = set()
    for i in range(46,len(y)):
        if truncate and ids[i] in skipped:
            continue
        obs = [2*x[i] if k=='ridge' else x[i] for k in MODES]
        actions = [m.choose(q) for m,q in zip(models,obs)]
        paid = y[i,actions].tolist()
        for m,q,k,b in zip(models,obs,actions,paid,strict=True):
            m.feedback(q,k,b)
        out.append(dict(prefix=rows[i]['prefix'],launch=int(ids[i]),leg=rows[i]['leg'],
                        picks=actions,paid=paid))
        if actions[1]:
            skipped.add(ids[i])
    return dict(rows=out,stats=V.stats(out))


def report(rows,y):
    for k in ('launch','release'):
        assert {r[k] for r in rows[:46]}.isdisjoint(r[k] for r in rows[46:])
    full = compare(rows,y)
    cut = compare(rows,y,True)
    a,b = full['stats']['legal'],cut['stats']['legal']
    ok = a[1]>=a[0]+3 and full['stats']['lost'][1]<=1 and a[1]>max(a[2:5]) and b[1]>=b[0]
    return dict(full=full,cut=cut,passed=ok)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    rows = _read(S.ROOT/'summary.json')['rows']
    with np.load(S.DATA) as d:
        s = report(rows,d['legal'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),**s))
    print(s['full']['stats'],s['cut']['stats'],s['passed'])


if __name__=='__main__':
    for task in sys.argv[1:]:
        globals()[task]()

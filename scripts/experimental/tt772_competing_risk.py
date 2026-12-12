"""Learn competing causes of failure from the selected movement's award alone."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.special import expit
from . import tt771_residual_library as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt772_competing_risk')
PLAN = ROOT/'protocol.json'
ROLES = ('hold','wide','simple','prior','reset','positive','negative','carry','locked')
R = np.arange(55.,106.,2.)
Y = np.arange(2.9,4.51,.08)
COST = .06


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    C.check()
    src = C.ROOT/'summary.json'
    assert _read(src)['advance']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in
        [Path(__file__),Path(C.__file__),C.PLAN,src]},
        method='TT771 ordinary approaches in recorded game order. On every active shot '
        'compare competing risks of missing the paddle and hitting long, assuming a '
        '12mm center correction effect and 0.30m shortening from the brake. Discrete '
        'independent Gaussian priors on tolerable radius (80 +/-10mm) and range '
        '(3.65 +/-.35m). Success probability 0.98 times one minus each independent '
        'hazard, .8 times a logistic of excess over tolerance scaled by 5mm or .15m. '
        'Choose greatest expected improvement over holding, cost .06 each change. Update '
        'the full joint probability with only the selected award in TT771 rehearsal. '
        'For ineligible contexts issue original, no update. Reset per streak, no updates, '
        'wins or losses only, carry across all, and lock after closing. Additional simple '
        'control center if radius >=70mm, else brake if range >3.3. Prior activation '
        'choices informed by exploratory pooled comparisons on these same panels.',
        gate='Seek >=4 net saves on each, <=2 losses on each, no net opening loss and '
        'more wins pooled than prior and reset before native test. Compare against '
        'simple and TT758, positive/negative only and retention. No online motor claim.'))


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.logp = -.5*((R[:,None]-80.)/10.)**2-.5*((Y[None,:]-3.65)/.35)**2
        self.n = [0,0]
        if state is not None:
            self.logp[:] = state['logp']
            self.n = list(state['n'])

    def state(self):
        return dict(logp=self.logp.tolist(),n=self.n.copy())

    @staticmethod
    def likelihood(k):
        r = 1000.*k['r']-np.array([0.,12.,0.])
        y = k['depth']-np.array([0.,0.,.30])
        rim = .8*expit((r[:,None,None]-R[None,:,None])/5.)
        long = .8*expit((y[:,None,None]-Y[None,None,:])/.15)
        return .98*(1.-rim)*(1.-long)

    def action(self,k):
        if self.role=='hold' or not C.active(k):
            return 0
        if self.role=='simple':
            return 1 if k['r']>=.07 else 2 if k['depth']>3.3 else 0
        w = np.exp(self.logp)
        value = np.sum(self.likelihood(k)*w,axis=(1,2))/w.sum()
        return int(np.argmax(value-[0.,COST,COST]))

    def observe(self,k,action,won):
        if (self.role in ('prior','simple','hold') or not C.active(k) or
                (self.role=='positive' and not won) or (self.role=='negative' and won)):
            return
        y = self.likelihood(k)[action]
        self.logp += np.log(y if won else 1.-y)
        self.logp -= self.logp.max()
        self.n[int(won)] += 1

    def mean(self):
        w = np.exp(self.logp)
        return [float(w.sum(1)@R/w.sum()),float(w.sum(0)@Y/w.sum())]


def play(rows,mem,update=True,reset=False):
    trace = []
    for v in rows:
        if 'grades' not in v:
            continue
        if reset and (not trace or trace[-1][0][0]!=v['key'][0]):
            mem = Memory(mem.role)
        k = v['k']
        action = v['original'] if mem.role=='wide' else mem.action(k)
        won = bool(v['grades'][action][1])
        if update and mem.role!='wide':
            mem.observe(k,action,won)
        trace.append([v['key'],action,won,bool(v['grades'][0][1]),v['first']])
    _,a,w,b,f = zip(*trace)
    w,b,f = np.array(w),np.array(b),np.array(f)
    return dict(n=len(w),wins=int(w.sum()),gain=int(sum(w&~b)),loss=int(sum(~w&b)),
                opening=int(w[f].sum()),base=int(b.sum()),actions=np.bincount(a,minlength=3).tolist(),
                mean=mem.mean(),trace=trace)


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    old = _read(C.ROOT/'summary.json')['rows']
    a,b = [[v for v in old if v['panel']==k] for k in C.PANELS]
    out = {}
    for role in ROLES:
        mem = Memory(role)
        first = play(a,mem,reset=role=='reset')
        retain = play(a,mem,False)
        state = mem.state()
        if role=='reset':
            mem = Memory(role)
        later = play(b,mem,role!='locked',role=='reset')
        after = play(a,mem,False)
        out[role] = dict(first=first,later=later,before=retain['wins'],after=after['wins'],
                         state=state,end=mem.state(),total=first['wins']+later['wins'])
        print(role,*[(x['wins'],x['gain'],x['loss'],x['actions'],x['opening']) for x in [first,later]],retain['wins'],after['wins'])
    win = out['carry']
    passed = all(win[p]['wins']>=win[p]['base']+4 and win[p]['loss']<=2 and
        win[p]['opening']>=out['hold'][p]['opening'] for p in ['first','later']) and (
        win['total']>max(out[k]['total'] for k in ('prior','reset')))
    print(passed)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),out=out,advance=passed,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()

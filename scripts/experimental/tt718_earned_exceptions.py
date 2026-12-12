"""Keep both direct motor programs and remember only demonstrated changes in legality."""
from pathlib import Path
from multiprocessing import get_context
import sys

import numpy as np
from . import tt717_paid_replay as R
from .tt4_transfer_trial import _read,_write,_hash

T = R.T
M,V,G = T.M,T.V,T.G
ROOT = Path('artifacts/tt718_earned_exceptions')
PLAN = ROOT/'protocol.json'
TRAIN = ROOT/'memory.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    R.check()
    assert not _read(R.TRAIN)['advance']
    paths = [Path(__file__),Path(R.__file__),Path(T.__file__),T.TRAIN,T.PLAN,R.PLAN,R.TRAIN,
             M.D.T.PLAN,*[M.D.T.path(g) for g in _read(M.D.T.PLAN)['games'] if g['role']=='practice']]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method='Use the two fixed TT716 experts after acquisition. Default to the latest. Rehearse '
        'all 115 earlier and then 32 later flagged arrivals in order from their archived paired grades. '
        'First choose from current memory, then observe the outcomes of both stored policies in training. '
        'If they differ, remember the signed contact error and timing of the ordinary TT655 drive, '
        'projected width and lateral speed, together with the winning expert. Use the nearest remembered '
        'exception within two normalized units. No query of the other expert outcome before selection. '
        'Measure both orders of retention against weight replay and against identical memory with '
        'no earlier examples. Transfer frozen and with causal single-action updates on all 22 TT568 '
        'flagged historical arrivals. If the active policy fails, remember the other choice as an '
        'unverified suggestion. A success records the selected expert. No use of counterfactual credit '
        'in that stream. Also report reset, positive credit only, and frozen experts. The experts '
        'have seen the rehearsal data, hence only TT568 tests course transfer.',
        gate='Require retention of all 56 earlier and all 26 later successes in exact rehearsal. '
        'Require updating warm policy to score >=15/22 with <=1 loss vs drive, and to exceed the '
        'fixed latest, reset and positive-only online to support transfer and negative credit. '
        'No further change to this memory on failure. No qualification.'))


def check():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    return R.check()


def context(x,z):
    dt = (-1.53-x[:,1])/x[:,4]
    return np.c_[G.tangent(z)[:,[0,2]]/.05,60*z[:,0]/2.,(x[:,0]+dt*x[:,3])/.2,x[:,3]/.8]


def packet(rows,model):
    s,x,d = [np.stack(a) for a in zip(*(V.readout(model,r['history']) for r in rows))]
    z = V.projection(model,s,x,d)
    return context(x,z)[z[:,4]>=.06]


class Memory:
    def __init__(self,state=()):
        self.rows = list(state)

    def choose(self,x):
        if not self.rows:
            return 1
        # A more recent observation breaks a tie in distance.
        keys = np.array([k for k,_ in self.rows[::-1]])
        dist = np.sum((keys-x)**2,axis=1)
        i = int(np.argmin(dist))
        return self.rows[-1-i][1] if dist[i]<=4. else 1

    def award(self,x,action,paid,positive_only=False):
        if paid or not positive_only:
            self.rows.append((x.tolist(),int(action if paid else 1-action)))

    def rehearse(self,x,ok):
        if ok[0]!=ok[1]:
            self.rows.append((x.tolist(),int(ok[1])))


def stream(mem,keys,y,mode):
    actions = []
    for x,ok in zip(keys,y,strict=True):
        a = mem.choose(x)
        actions.append(a)
        if mode=='paired':
            mem.rehearse(x,ok)
        elif mode in ('online','positive'):
            mem.award(x,a,ok[a],mode=='positive')
        else:
            assert mode=='frozen'
    return np.array(actions)


def score(y,actions):
    return y[np.arange(len(y)),actions]


def train():
    prev = check()
    with np.load(M.BANK) as z:
        model = M.Model(z)
    mem = Memory()
    sets = {}
    for role,rows in [('retention',T._read(T.P.R.BANK)['rows']),('practice',T.H.collect('practice')[0])]:
        x = packet(rows,model)
        y = np.array(prev[role]['grades'])[:,[1,3],1].astype(bool)
        assert prev[role]['arrivals']==[v[-1] for v in T.prepare(rows,model)]
        assert len(x)==len(y)
        a = stream(mem,x,y,'paired')
        sets[role] = x,y,int(score(y,a).sum())
    out = {}
    for k,(x,y,n) in sets.items():
        earned = score(y,stream(mem,x,y,'frozen'))
        assert np.array_equal(earned,y.any(1))
        out[k] = dict(during=n,after=int(earned.sum()),prior=int(y[:,0].sum()),latest=int(y[:,1].sum()))
    print(out,len(mem.rows))
    _write(TRAIN,dict(protocol=_hash(PLAN),rows=mem.rows,results=out))


def transfer():
    prev = check()
    bank = _read(TRAIN)
    assert bank['protocol']==_hash(PLAN)
    with np.load(M.BANK) as z:
        model = M.Model(z)
    x = packet(list(M.D.prior.records('practice')),model)
    inputs = R.held()
    assert len(x)==len(inputs[0]['transfer'])==22
    T.E.F.compiled()
    with get_context('fork').Pool(4,initializer=T.init) as workers:
        env = T.Practice(workers,*inputs)
        comparison = T.panel(env,'transfer',np.array(prev['w'])[[0,1,3]])
    ok = np.array(comparison['grades'])[:,:,1].astype(bool)
    assert ok[:,0].sum()==11
    results = {}
    for role in ('online','reset','positive','frozen'):
        mem = Memory(bank['rows'] if role!='reset' else [])
        a = stream(mem,x,ok[:,1:],'online' if role=='reset' else role)
        earned = score(ok[:,1:],a)
        results[role] = dict(wins=int(earned.sum()),saves=int(sum(earned&~ok[:,0])),
                             losses=int(sum(~earned&ok[:,0])),actions=a.tolist())
    current = results['online']
    passed = current['wins']>=15 and current['losses']<=1 and current['wins']>max(
        int(ok[:,2].sum()),results['reset']['wins'],results['positive']['wins'])
    print({k:[v['wins'],v['saves'],v['losses']] for k,v in results.items()},passed)
    _write(ROOT/'transfer.json',dict(training=_hash(TRAIN),results=results,experts=comparison,
          cpu=env.cpu,advance=passed,ceiling=int(ok[:,1:].any(1).sum())))


if __name__=='__main__':
    {'design':design,'train':train,'transfer':transfer}[sys.argv[1]]()

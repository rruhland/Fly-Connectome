"""Maintain an earlier motor skill by reissuing paid practice during parameter updates."""
from pathlib import Path
from multiprocessing import get_context
import sys

import numpy as np

from . import tt716_shared_reflex as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt717_paid_replay')
PLAN = ROOT/'protocol.json'
TRAIN = ROOT/'practice.json'
M = T.M


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    prev = _read(T.TRAIN)
    assert prev['retention']['stats']['legal']==[47,56,47,50,33]
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.TRAIN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Start from the same TT716 prior after 115 flagged TT678 approaches. Repeat '
        'TT708 training with the same seed, population, step sizes and number of generations. '
        'For every proposed policy, rehearse the 56 earlier earned strokes as well. Subtract one '
        'per forgotten return from the total utility on the 32 current lessons. Require the '
        'incumbent to match or beat itself with all 88 evaluations included. Keep all policies '
        'shared across every receipt. Compare the actual earlier and current outcomes with '
        'TT716 update without rehearsal. Test conditional generalization only on the historical '
        '22 TT568 flagged receipts not used in either stage. No additional TT710 selection.',
        gate='Require no more than two of the 56 earlier awards lost, >=24/32 on the newer '
        'course and an improvement in summed count over no rehearsal. Only if passed, test on '
        'TT568 requiring >=4 net wins vs unchanged drive, <=1 loss and at least as many legal '
        'as without rehearsal before a native historical comparison. No qualification.'))


def check():
    T.check()
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    return _read(T.TRAIN)


def utility(z,paid):
    n = len(paid)
    return n*T.fitness(z[:n],paid)-(1.-z[n:,:,1]).sum(0)


def retention(old,new):
    a,b = old.astype(bool),new.astype(bool)
    return dict(kept=int((a&b).sum()),lost=int((a&~b).sum()),added=int((~a&b).sum()))


def fit(env,prev):
    past = prev['retention']
    assert [x[4] for x in env.data['earlier']]==past['arrivals']
    old = np.array(past['grades'])[:,1,1].astype(bool)
    env.data['mixed'] = env.data['practice']+[x for x,p in zip(env.data['earlier'],old,strict=True) if p]
    assert len(env.data['mixed'])==88
    paid = np.array(prev['practice']['grades'])[:,0,1]
    rng = np.random.default_rng(T.SEED+1)
    w = np.array(prev['w'][1])
    history = []
    for j in range(4):
        noise = rng.normal(size=(8,3,5))*(.024*.78**j)
        population = np.concatenate([w[None,:,:],w+noise,w-noise])
        z = env.trial('mixed',population)
        elite = np.argsort(-utility(z,paid),kind='stable')[:4]
        pooled = population[elite].mean(0,keepdims=True)
        z = np.concatenate([z,env.trial('mixed',pooled)],axis=1)
        value = utility(z,paid)
        choice = int(np.argmax(value))
        w = np.concatenate([population,pooled])[choice]
        counts = z[:,:,1]
        history.append(dict(utility=value.tolist(),choice=choice,w=w.tolist(),
                            paid=counts[:32].sum(0).tolist(),kept=counts[32:].sum(0).tolist()))
        print(j,choice,history[-1]['paid'][choice],history[-1]['kept'][choice],flush=True)
    heads = np.concatenate([np.array(prev['w'])[[0,1,3]],w[None,:,:]])
    before = T.panel(env,'earlier',heads)
    after = T.panel(env,'practice',heads)
    for a,b in ((before,past),(after,prev['practice'])):
        np.testing.assert_allclose(np.array(a['grades'])[:,:3],np.array(b['grades'])[:,[0,1,3]],atol=1.e-9,rtol=0.)
    kept = [retention(old,y) for y in np.array(before['grades'])[:,:,1].T]
    total = np.array(before['stats']['legal'])+after['stats']['legal']
    advance = bool(kept[3]['lost']<=2 and after['stats']['legal'][3]>=24 and total[3]>total[2])
    print(kept,advance,env.cpu,env.calls)
    _write(TRAIN,dict(protocol=_hash(PLAN),roles=['drive','prior','no_replay','replay'],w=heads.tolist(),
          earlier=before,practice=after,old_wins=kept,history=history,cpu=env.cpu,calls=env.calls,advance=advance))


def transfer(env):
    train = _read(TRAIN)
    assert train['protocol']==_hash(PLAN) and train['advance']
    z = T.panel(env,'transfer',np.array(train['w']))
    a = z['stats']
    assert a['legal'][0]==11
    passed = a['legal'][3]>=15 and a['lost'][3]<=1 and a['legal'][3]>=a['legal'][2]
    print(passed)
    _write(ROOT/'transfer.json',dict(train=_hash(TRAIN),panel=z,advance=passed,cpu=env.cpu,calls=env.calls))


def held():
    rows = list(M.D.prior.records('practice'))
    history = {r['case'][k] for r in T._read(T.P.R.BANK)['rows']+T.H.collect('practice')[0] for k in ('id','parent')}
    assert not history.intersection(r['case'][k] for r in rows for k in ('id','parent'))
    with np.load(M.BANK) as z:
        model = M.Model(z)
    data = T.prepare(rows,model)
    assert len(data)==22
    return dict(transfer=data),model.actor.gain,model.limits[0]


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        prev = check()
        assert cmd in ('fit','transfer')
        s = T.setup() if cmd=='fit' else held()
        T.E.F.compiled()
        with get_context('fork').Pool(4,initializer=T.init) as workers:
            env = T.Practice(workers,*s)
            fit(env,prev) if cmd=='fit' else transfer(env)

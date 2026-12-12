"""Sequentially teach a rolling optical skill only those displacements supported by paid contrasts."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt742_refresh_code as T
from .tt4_transfer_trial import _read,_write,_hash

Q,U = T.Q,T.U
ROOT = Path('artifacts/tt743_tolerated_movement')
PLAN = ROOT/'protocol.json'
ROLES = ('before','trained','positive')
POINTS = np.array(Q.WEIGHTS)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    Q.check()
    src = T.ROOT/'summary.json'
    files = [Path(__file__),Path(T.__file__),Path(Q.__file__),src,T.BANK,T.PLAN,Q.PLAN,
             Q.ROOT/'summary.json',*[Q.path(i) for i in range(44)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On TT712 practice in order, use a separate recursive kernel correction at each '
        'of eleven TT742 visual readings, with the same 960-demo drive prior. After a TT741 '
        'practice receipt expose its four scored movements. Project current code onto their '
        'one observed axis. If the nearest tested movement failed, shift just that component '
        'to the nearest paid value. Zero innovation if already paid. Store a covariance '
        'constraint either way. Skip receipts with no successful alternative. Counterpart '
        'receives the mean paid code only, no negative contrasts. Gaussian optical similarity '
        'with scale one, regularization .1. Rescore each actual issued movement on unchanged '
        'TT670 practice approaches before seeing its labels and again after all training. '
        'TT742 frozen and ordinary are prior controls. Report transfer to other unlabeled '
        'receipts within training and effect on previously earned movements. This uses deliberate '
        'training interventions. No alternative scores during action selection. Known historical panels.',
        gate='Require endpoint >=335/349 nominal legal with <=4 TT742 wins spoiled and gains '
        'on the 44 lessons, more legal than positive-only, and no net loss on the other 305. '
        'Require >=330 during the sequence. Only then assess frozen TT710 generalization.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def innovation(y,target,pred,paid):
    # The only identified movement dimension is the tested segment direction.
    delta = pred-target
    t = (y-target)@delta/max(1.e-12,delta@delta)
    j = np.argmin(np.abs(POINTS-t))
    if paid[j]:
        return np.zeros_like(y)
    feasible = POINTS[paid]
    return (feasible[np.argmin(abs(feasible-t))]-t)*delta


class Correction:
    def __init__(self):
        self.x = np.empty((0,6))
        self.inv = np.empty((0,0))
        self.w = np.empty((0,40))

    def kernel(self,k):
        return np.exp(-.5*np.sum((self.x-k)**2,axis=1))

    def read(self,k):
        return self.kernel(k)@self.w

    def add(self,k,error):
        sim = self.kernel(k)
        u = self.inv@sim
        gain = 1./(1.1-u@sim)
        direction = np.r_[-u,1.]
        self.inv = np.pad(self.inv,((0,1),(0,1)))+gain*np.outer(direction,direction)
        self.w = np.vstack([self.w,np.zeros(40)])+gain*np.outer(direction,error)
        self.x = np.vstack([self.x,k])


def issue(prior,systems):
    out = np.empty((len(systems),20,5))
    for j,(key,base) in enumerate(prior):
        y = np.array([base+system[j].read(key) for system in systems])
        drives = Q.decode(y)
        stop = 20 if j==10 else j+1
        out[:,j:stop] = drives[:,j:stop]
    return out


def course(rows):
    policy = T.Policy()
    lessons = {v['case']['arrival']:v for v in [_read(Q.path(i)) for i in range(44)]}
    systems = [[Correction() for _ in range(11)] for _ in range(2)]
    inputs,old,info = [],[],[]
    for h,_,d,c,_ in rows:
        prior = []
        for j in range(11):
            k = T.L.key(h[14+j]['x'])
            prior.append((k,policy.policy[j].predict(k)[:40]))
        inputs.append(prior)
        old.append(issue(prior,systems[:1])[0])
        if c['arrival'] not in lessons:
            continue
        v = lessons.pop(c['arrival'])
        paid = np.array([r['legal'] for r in v['results']])
        if not paid.any():
            continue
        target,pred = np.array(v['target']),np.array(v['pred'])
        average = target+POINTS[paid].mean()*(pred-target)
        changed = 0
        for j,(k,base) in enumerate(prior):
            a,b = systems[0][j],systems[1][j]
            error = innovation(base+a.read(k),target,pred,paid)
            changed += int(np.linalg.norm(error)>1.e-10)
            a.add(k,error)
            b.add(k,average-base-b.read(k))
        info.append(dict(arrival=c['arrival'],changed=changed,wins=int(sum(paid))))
    assert not lessons
    final = [issue(v,systems) for v in inputs]
    return np.concatenate([np.array(old)[:,None],np.array(final)],axis=1),info


def trial(args):
    h,d = args
    start = process_time()
    a = U.actor
    limits = T.M.D.prior.limits()
    def one(y):
        def command(j,x,q,prev,ref):
            return a.act('optical',y[j],q,prev,ref,limits)
        body = U.R.prepare(U.T.grader,h,limits,command)
        return U.E.grade(U.T.grader,y[None,10:],a.gain,*body,limits[0])[0]
    return np.stack([one(v) for v in d]),process_time()-start


def stats(y):
    return dict(legal=y.sum(0).tolist(),lost=(~y&y[:,:1]).sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist())


def run():
    check()
    start = process_time()
    rows = list(T.cases('practice'))
    src = _read(T.ROOT/'summary.json')
    assert [r[-2]['arrival'] for r in rows]==src['arrivals']
    d,info = course(rows)
    setup = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as workers:
        v,cpu = zip(*workers.map(trial,[(r[0],y) for r,y in zip(rows,d,strict=True)],chunksize=2))
    y = np.c_[np.array(src['grades'])[:,3,1],np.stack(v)[:,:,1]].astype(bool)
    mask = np.array([r[-1] or not r[-2]['paid'] for r in rows])
    assert sum(mask)==44 and np.array_equal(y[0,1:2],y[0,:1])
    a = stats(y)
    a.update(lessons=stats(y[mask]),other=stats(y[~mask]),prep=setup,cpu=sum(cpu),
             paid_lessons=len(info),corrected=sum(v['changed']>0 for v in info))
    original,stream,final,positive = a['legal']
    a['advance'] = bool(final>=335 and final>positive and a['lost'][2]<=4 and stream>=330 and
        y[mask,2].sum()>y[mask,0].sum() and y[~mask,2].sum()>=y[~mask,0].sum())
    print(a)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['refresh',*ROLES],results=a,
        lessons=info,grades=np.stack(v).tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()

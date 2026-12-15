"""CL081. Learn signed whole-paddle tracking residuals, one issued stroke at a time."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import stand,wing_drive as w
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl081_pose_feedback')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'practice.npz'
ROLES = ('carry','frozen','reset','wins','failures','limit','speed')
MIX = np.array([1.,1.,1.,.15,.15,.15])


def observations(arm,initial,angles,ticks,rate,encoder):
    k = np.floor(ticks-1.)
    target = angles+(k-ticks)[:,None]*rate
    travel = target-initial
    step = .8*(5.2/60)
    available = (k+1)[:,None]*step
    demand = travel/available
    limited = initial+np.clip(travel,-available,available)
    side = np.where(angles[:,0]>=0,1.,-1.)
    mirror = np.ones_like(travel)
    mirror[:,[0,4]] = side[:,None]
    factors = np.ones((len(side),6))
    factors[:,[0,3]] = side[:,None]
    def pose(q):
        return arm.pose(q)*factors*MIX
    desired,prior,actual = pose(target),pose(limited),pose(encoder)
    feature = np.column_stack([np.ones(len(k)),demand*mirror,
             np.maximum(abs(demand)-.7,0.)*mirror*np.sign(demand),
             rate*mirror/step,angles[:,:4]*mirror[:,:4],ticks/20-1])
    return feature,prior-desired,actual-desired,np.max(abs((angles-initial)/ticks[:,None]),axis=1)


class Learner:
    def __init__(self,n):
        self.A = np.eye(n)*4.
        self.b = np.zeros((n,6))
        self.coef = np.zeros_like(self.b)

    def update(self,x,residual):
        self.A += np.outer(x,x)
        self.b += np.outer(x,residual)
        self.coef = np.linalg.solve(self.A,self.b)


def prepare(arm,f):
    x,prior,measured,speed = observations(arm,f['initial'],f['target'][:,7:12],
                                          60*f['target'][:,0],f['rate'],f['encoder'])
    return dict(x=x,prior=prior,measured=measured,speed=speed,win=f['win'],stress=f['stress'],
                index=f['index'],choices={i:np.flatnonzero(f['index']==i) for i in np.unique(f['index'])})


def play(memory,d,order,role,update=True,anchor=None):
    selected = np.full(len(order),-1,int)
    errors = np.full((len(order),3),np.nan)
    for slot,i in enumerate(order):
        r = d['choices'].get(i)
        if r is None:
            continue
        x,prior = d['x'][r],d['prior'][r]
        prediction = prior+x@memory.coef
        score = d['speed'][r] if role=='speed' else np.linalg.norm(prediction,axis=1)
        pos = score.argmin()
        j = selected[slot] = r[pos]
        if not update:
            continue
        y = d['measured'][j]
        win = d['win'][j]
        if anchor is not None:
            outputs = np.stack([prediction[pos],prior[pos]+x[pos]@anchor,prior[pos]])
            errors[slot] = np.linalg.norm(outputs-y,axis=1)*1000.
        if role in ('limit','speed') or (role=='wins' and not win) or (role=='failures' and win):
            continue
        memory.update(x[pos],y-prior[pos])
    return selected,errors


def schedule(ids,launch,rng):
    if rng is None:
        return ids
    return np.concatenate([ids[launch[ids]==k] for k in rng.permutation(np.unique(launch[ids]))])


def transfer(p,q,early,late,role):
    memory = Learner(p['x'].shape[1])
    first,_ = play(memory,p,early,role)
    before,_ = play(memory,p,early,role,False)
    anchor = memory.coef.copy()
    if role=='reset':
        memory = Learner(p['x'].shape[1])
    second,errors = play(memory,q,late,role,role!='frozen',anchor)
    after,_ = play(memory,p,early,role,False)
    return dict(first=first,before=before,second=second,after=after,errors=errors)


def sources():
    return w.transfer.memory.DATA,w.transfer.DATA,w.base.ROOT/'cases.json'


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    arm.coef[:3,0] += stand.DELTA
    paths = sources()
    files = {Path(__file__),PLAN,DATA,*paths,body.MODEL,Path(body.__file__),Path(stand.__file__)}
    for path in paths[:2]:
        meta = path.parent/'cases.json'
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.add(meta)
    with np.load(paths[0]) as f,np.load(paths[1]) as g:
        p,q = prepare(arm,f),prepare(arm,g)
    rows = _read(paths[2])['rows']
    ids = np.flatnonzero([not r['low'] for r in rows])
    launch = np.array([r['launch'] for r in rows])
    assert set(launch[ids[ids<61]]).isdisjoint(launch[ids[ids>=61]])
    results = []
    for k in range(25):
        rng = None if not k else np.random.default_rng(81000+k)
        early,late = [schedule(g,launch,rng) for g in (ids[ids<61],ids[ids>=61])]
        records = [transfer(p,q,early,late,role) for role in ROLES]
        entry = {name:np.stack([r[name] for r in records]) for name in records[0]}
        results.append(dict(early=early,late=late,**entry))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in results]) for k in results[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()

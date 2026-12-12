"""Reinterpret descending sightings through a physical and learned bounce."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt806_intercept_games as D
from .tt4_transfer_trial import _read,_write,_hash

L = D.G.L
B,U = L.D,L.D.U
ROOT = Path('artifacts/tt813_bounce_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('original','free','physical','reset','positive','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (D,L,B,B.Q,U.R,D.M,D.C)]
    files += [Path(__file__),D.PLAN,D.ROOT/'summary.json',B.BANK,U.E.F.CPP]
    files += [D.ROOT/f'{name}-{i:02}.json.gz' for name in D.NAMES for i in range(24)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT811 in progress exposed an opening where a descending observation '
        'led to a projection through the table. Keep TT811 untouched. Use historical '
        'TT806 ordinary and slow approaches. At +6 flag vertical velocity below -1 m/s '
        'and height below 1.1 m. All 32 outcomes and certain timing distributions seen. '
        'Use TT766 field on flagged shots until its normal release. For descending '
        'packets supply projected receive-line coordinates via analytic table rebound, '
        'with or without earlier learned residual. Use actual optical input once rising. '
        'Train after each award on descending packets before the first rising phase, '
        'using later public inbound projection and no trajectory labels. Compare reset, '
        'wins only, no rebound and unchanged TT806. Historical nominal grading only.',
        gate='Require >=80% baseline agreement, >=3 net modeled gains over TT806, '
        '<=1 loss, positive on two panels, > free and at least two actual failures '
        'fixed also in rehearsal. For learning require beating reset and physical. '
        'Otherwise stop this early field. Report held +6 height accuracy separately.'))


def descending(x):
    return bool(x is not None and x[4]<-.85 and x[5]<-1. and x[2]<1.10)


def project(x):
    x = np.array(x)
    vx,vy,vz = x[3:]
    # Gravity to table, then velocity retention in-plane and normal restitution.
    t = max(0.,(vz+np.sqrt(max(0.,vz*vz+19.62*(x[2]-.78))))/9.81)
    a = np.array([x[0]+vx*t,x[1]+vy*t,.78,.91*vx,.91*vy,-.88*(vz-9.81*t)])
    k = B.Q.project(a)
    k[0] += 60*t
    return k,np.r_[1.,t*10,vy+3.7,vz+2.,vx,(x[2]-.85)*5.,k[0]/15.-1.]


class Bounce:
    def __init__(self):
        self.a = np.eye(7)*5.
        self.b = np.zeros((7,6))

    def predict(self,x):
        k,u = project(x)
        return k+u@np.linalg.solve(self.a,self.b)

    def update(self,ticks,won):
        goal = label(ticks)
        if goal is None:
            return
        group = []
        for j,r in enumerate(ticks[:11]):
            x = r['x']
            if x is not None and x[5]>.5:
                break
            if descending(x):
                k,u = project(x)
                delta = goal-k
                delta[0] -= j
                group.append((u,np.clip(delta,-B.Q.SCALE,B.Q.SCALE)))
        for u,y in group:
            weight = (1. if won else 4.)/len(group)
            self.a += weight*np.outer(u,u)
            self.b += weight*np.outer(u,y)


def label(ticks):
    for j,v in enumerate(ticks):
        x = v['x']
        if j>6 and x is not None and x[1]<=-1.30 and x[4]<-.85 and x[5]>-1.:
            y = B.Q.project(x)
            y[0] += j
            return y


def drive(m,x,role,model):
    if role=='free' or not descending(x):
        return m.free(x)
    k = project(x)[0] if role=='physical' else model.predict(x)
    return m.field.predict(k/B.Q.SCALE).reshape(10,5)


def trial(m,w,tape,slow,role,model):
    ticks = w['ticks']
    original = role=='original'
    if original and not slow:
        a,b = ticks[9:11]
        body = tuple(map(np.array,(b['q'],a['q'],b['ref'])))
        x = b['x']
        d = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])[0]
        return D.N.R.L.grade((w['pre']+ticks[:11],d[None]))[0][0]
    t = B.release(w)
    h = w['pre']+ticks[:t+1]
    fast,g = U.E.D.T.fast,U.T.grader
    with patch.object(fast,'WARMUP',20):
        fast.load_state(g,h,20)
    e = g.engine
    stride,lo,hi = m.limits
    q,prev,ref = map(np.asarray,(h[20]['q'],h[19]['q'],h[20]['ref']))
    for j in range(6,t):
        x = h[14+j]['x']
        d = drive(m,x,'free' if original else role,model)
        u = m.actor.act('optical',d[0],q,prev,ref,m.limits)
        ref = np.clip(ref+stride*u,lo,hi)
        prev,q = q,U.R.propagate(e,ref)
        with patch.object(e,'propagate',lambda *_:None):
            y = np.asarray(h[15+j]['x'])
            packet = fast.SimpleNamespace(time=(j+15)*e.twin.control_dt,bounced=False,
                                           advance=lambda _,x=y:(x[:3],x[3:]))
            e.observe(j+15,fast.SimpleNamespace(latest=packet),q,ref)
    assert e.sync()
    g.decision_tick = e.tick
    x = h[-1]['x']
    assert not descending(x)
    d = m.finish(x,q,prev,ref)
    return U.E.grade(g,d[None],m.actor.gain,q,prev,ref,stride)[0].tolist()


def cases():
    m = D.Motor()
    models = {k:Bounce() for k in ROLES[3:]}
    for name in D.NAMES:
        for i in range(24):
            models['reset'] = Bounce()
            _,g = D.M.resolve(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    x = w['ticks'][6]['x']
                    if descending(x):
                        slow = bool(c['eligibility'].get('slow'))
                        z = [project(x)[0]]+[v.predict(x) for v in models.values()]
                        y = [trial(m,w,p['actions'],slow,key,models.get(key)) for key in ROLES]
                        target = label(w['ticks'])
                        yield dict(panel=name,i=i,j=j,k=k,paid=c['legal'],slow=slow,
                                   grades=y,pred=[float(v[2]) for v in z],
                                   target=None if target is None else float(target[2]))
                    for key,v in models.items():
                        if key!='positive' or c['legal']:
                            v.update(w['ticks'],c['legal'])


def stats(rows):
    y = np.array([v['grades'] for v in rows])[:,:,1].astype(bool)
    legal = np.array([v['paid'] for v in rows])
    error = [np.abs(np.subtract(v['pred'],v['target'])) for v in rows if v['target'] is not None]
    return dict(n=len(y),agree=int(sum(legal==y[:,0])),legal=y.sum(0).tolist(),
                gain=(~y[:,:1]&y).sum(0).tolist(),lost=(y[:,:1]&~y).sum(0).tolist(),
                real=(~y[:,:1]&y&~legal[:,None]).sum(0).tolist(),visible=len(error),
                mae=np.mean(error,axis=0).tolist() if error else None)


def run():
    for f in (PLAN,D.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    U.E.F.compiled()
    U.init()
    start = process_time()
    with D.context():
        rows = list(cases())
    s = stats(rows)
    panels = {k:stats([v for v in rows if v['panel']==k]) for k in D.NAMES}
    held = stats([r for r in rows if r['panel']!=D.NAMES[0]])
    w = s['legal']
    def gate(i):
        return (s['agree']>=.8*s['n'] and w[i]>=w[0]+3 and w[i]>w[1] and s['lost'][i]<=1
                and s['real'][i]>=2 and sum(v['legal'][i]>v['legal'][0] for v in panels.values())>=2)
    physical = gate(2)
    carry = gate(5) and w[5]>max(w[2:4])
    print(s,held,physical,carry)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,pooled=s,panels=panels,held=held,
        rows=rows,physical=physical,carry=carry,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()

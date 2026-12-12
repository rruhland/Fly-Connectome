"""Learn from the optical lag measured on both successful strokes and faults."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt767_slow_live as L
from .tt4_transfer_trial import _read,_write,_hash

D = L.D
ROOT = Path('artifacts/tt774_optical_lag')
PLAN = ROOT/'protocol.json'
ROLES = ('analytic','gated','reset','positive','negative','uniform','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    L.check()
    D.check()
    files = [Path(__file__),Path(D.__file__),Path(L.__file__),D.PLAN,L.PLAN,
             D.ROOT/'summary.json',L.ROOT/'summary.json']
    for f,h in _read(L.ROOT/'summary.json')['files'].items():
        assert _hash(L.ROOT/f)==h
        files.append(L.ROOT/f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Learn when an incoming ball will outlast the 20 command movement. At cue +6 '
        'predict constant-velocity remaining time to -1.53. Estimate its residual using '
        'recursive ridge from the first later public approach at or beyond -1.30. Weight '
        'faults four times and successes once. Activate TT766 for estimated exhaustion. '
        'Reference TT754 then TT756 recorded histories. First block uses TT766 model grades '
        'for changed shots, TT756 has actual paired TT767 references. Both use the original '
        'camera lag for credit even for changed actions, which needs a later live check. '
        'Retain unknown interventions as unresolved. Report worst case. Initial exploratory '
        'inspection included lag distribution and timing of failures on both panels.',
        gate='Require >=6 guaranteed native paired saves, no known losses and <=1 unresolved '
        'on TT756, both opening failures repaired, >=2 more net than analytic and >reset '
        'on later, and lower pre-update arrival MAE vs reset on later. Report earlier '
        'retention, hard gate, locked, wins, faults and uniform. No claim of direct play.'))


def read(x):
    t = D.remaining(x)
    a = (t-10.)/3.
    b = (x[4]+3.7)/.7
    return t,np.array([1.,a,b,a*b,max(0.,-x[5])/2.])


def target(j,x):
    if j>6 and x is not None and x[4]<-.85 and x[1]<=-1.30:
        return j-6+D.remaining(x)


class Clock:
    def __init__(self,role,state=None):
        self.role = role
        self.a = np.diag([4.,10.,10.,10.,10.])
        self.b = np.zeros(5)
        self.n = [0,0]
        if state is not None:
            self.a[:] = state['a']
            self.b[:] = state['b']
            self.n = list(state['n'])

    def state(self):
        return dict(a=self.a.tolist(),b=self.b.tolist(),n=self.n.copy())

    def predict(self,x):
        t,u = read(x)
        lag = np.clip(u@np.linalg.solve(self.a,self.b),0.,3.)
        f = float(t+lag)
        use = L.trigger(x) if self.role=='gated' else f>=14.
        return f,bool(use)

    def update(self,x,y,won):
        if (self.role in ('analytic','gated') or y is None or
            (self.role=='negative' and won) or (self.role=='positive' and not won)):
            return
        t,u = read(x)
        w = 1. if won or self.role=='uniform' else 4.
        self.a += w*np.outer(u,u)
        self.b += w*u*(y-t)
        self.n[int(won)] += 1


def data():
    labels = {}
    for r in _read(D.ROOT/'summary.json')['rows']:
        if r['panel']=='closing':
            labels['closing',r['i'],r['j'],r['k']] = bool(r['grades'][3][1])
    for f in _read(L.ROOT/'summary.json')['files']:
        z = _read(L.ROOT/f)
        c = z['case']
        labels['replication',c['i'],c['j'],c['k']] = z['replay']['legal']
    for name,folder in D.SOURCES.items():
        for i in range(24):
            for j,pt in enumerate(_read(folder/f'frozen-{i:02}.json.gz')['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    key = (name,i,j,k)
                    x = w['ticks'][6]['x']
                    y = next((v for a,r in enumerate(w['ticks']) if (v:=target(a,r['x'])) is not None),None)
                    assert y is not None and L.trigger(x)==(key in labels)
                    yield dict(key=key,x=x,y=y,original=c['legal'],alt=labels.get(key),
                               first=k==0 and pt['opening_count']==0)


def assess(mem,rows,learn):
    choices,errors,active = [],[],[]
    for r in rows:
        if mem.role=='reset' and r['first']:
            mem = Clock(mem.role)
        pred,act = mem.predict(r['x'])
        answer = r['alt'] if act else r['original']
        if learn and answer is not None:
            mem.update(r['x'],r['y'],answer)
        errors.append(abs(pred-r['y']))
        if r['alt'] is not None:
            active.append(errors[-1])
        if act:
            choices.append(dict(key=r['key'],pred=pred,old=r['original'],new=answer,first=r['first']))
    saved = sum(v['new'] is True and not v['old'] for v in choices)
    lost = sum(v['new'] is False and v['old'] for v in choices)
    unknown = sum(v['new'] is None for v in choices)
    return dict(n=len(rows),issued=len(choices),saved=saved,lost=lost,unknown=unknown,
                worst=saved-lost-sum(v['old'] and v['new'] is None for v in choices),
                open_saved=sum(v['first'] and not v['old'] and v['new'] is True for v in choices),
                mae=float(np.mean(errors)),tail=float(np.mean(active)),choices=choices)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    D.check()
    start = process_time()
    rows = list(data())
    a,b = [[r for r in rows if r['key'][0]==name] for name in D.SOURCES]
    out = {}
    for role in ROLES:
        m = Clock(role)
        first = assess(m,a,True)
        state = m.state()
        before = assess(m,a,False)
        later = assess(m,b,role!='locked')
        after = assess(m,a,False)
        out[role] = dict(first=first,later=later,state=state,end=m.state(),before=before,after=after)
        print(role,first['worst'],later['issued'],later['worst'],later['unknown'],later['open_saved'],
              round(later['mae'],3),round(later['tail'],3),before['worst'],after['worst'])
    s = out['carry']['later']
    ok = (s['saved']>=6 and s['lost']==0 and s['unknown']<=1 and s['open_saved']==2
          and s['worst']>=out['analytic']['later']['worst']+2 and s['worst']>out['reset']['later']['worst']
          and s['mae']<out['reset']['later']['mae'])
    print(ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),out=out,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()

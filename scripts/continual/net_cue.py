"""CL051. Infer forthcoming motor demand from an early public optical reading."""
from pathlib import Path
from statistics import median
import sys
import numpy as np

from . import award_clock as clock
from .live_score import ROOT as STAND,_read,_write,digest

ROOT = Path('artifacts/cl051_net_cue')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('simple','carry','frozen','reset','wins','faults')


def crossing(p,x):
    return p is not None and x is not None and p[1]>.10>=x[1] and x[4]<-.85


def projection(x):
    # TT1730 with one possible bounce, checked against the original below.
    _,y,z,_,vy,vz = x
    dt = (-1.53-y)/min(-.5,vy)
    tb = (vz+np.sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    if vz<0 and tb<dt:
        tb = max(0.,tb)
        dt = (dt-tb)/.88
        z,vz = .78,.87*(9.81*tb-vz)
    return float(z+vz*dt-4.905*dt**2)


def features(x,age):
    h = projection(x)
    u = (np.array(x)-[0,.07,1.3,0,-4.,-1.])/[.3,.05,.25,1.,1.5,1.5]
    return h,np.r_[1.,u,(h-1.04)/.2,(age-30)/15.]


class Memory:
    def __init__(self):
        self.a = np.eye(9)
        self.b = np.zeros(9)

    def predict(self,feat):
        return float(feat@np.linalg.solve(self.a,self.b))

    def update(self,feat,error):
        self.a += np.outer(feat,feat)
        self.b += feat*error


def extract(pt,k):
    w = pt['windows'][k]
    pre = w['pre']
    gap = clock.elapsed(pt,k)
    lead = next((len(pre)-j for j in range(1,len(pre)) if j>len(pre)-gap and
                crossing(pre[j-1]['x'],pre[j]['x'])),0)
    return dict(id=pt['card']['id'],leg=k,x=pre[-lead]['x'] if lead else None,
                age=gap-lead,lead=lead,goal=projection(w['ticks'][0]['x']),
                won=pt['credit'][k]['legal'])


def stream(train,test,role):
    mem = Memory()
    result = []
    for i,r in enumerate(train+test):
        before = i<len(train)
        guess = None
        if r['x'] is not None:
            h,v = features(r['x'],r['age'])
            guess = h+mem.predict(v)
            if (role!='simple' and not (role=='frozen' and not before or role=='reset' and before)
                    and not (role=='wins' and not r['won'] or role=='faults' and r['won'])):
                mem.update(v,r['goal']-h)
        if not before:
            result.append(dict(**r,guess=guess))
    return result


def grade(rows):
    is_high = lambda r:r['guess'] is not None and r['guess']>1.04
    d = clock.grade([dict(low=r['goal']<=1.04,lead=r['lead'] if is_high(r) else 0,cue=0)
                     for r in rows])
    for k in ('cue','earlier','shorter'):
        del d[k]
    errors = [abs(r['guess']-r['goal'])*1000 for r in rows if r['guess'] is not None]
    return dict(d,mae=sum(errors)/len(errors) if errors else None,available=len(errors),total=sum(errors))


def assess(scores):
    def valid(role):
        return all(d[role]['all']['precision']>=.85 and d[role]['all']['recall']>=.8 and
                   d[role]['all']['median']>=10 for d in scores.values())
    def pooled(role):
        return sum(d[role]['all']['total'] for d in scores.values())
    improved = (all(d['carry']['all']['mae']<=.90*d[k]['all']['mae']
                    for k in ('simple','frozen','reset') for d in scores.values()) and
                all(pooled('carry')<pooled(k) for k in ('wins','faults')))
    chosen = 'carry' if valid('carry') and (improved or not valid('simple')) else (
             'simple' if valid('simple') else None)
    return dict(chosen=chosen,improved=improved)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1730_approach_history as ref
    paths = [Path(__file__).resolve().relative_to(Path.cwd()),Path(ref.__file__).resolve().relative_to(Path.cwd()),
             PLAN,clock.early.ROOT/'cases.json',STAND/'results.json',Path(clock.__file__).resolve().relative_to(Path.cwd())]
    panels = dict(tt2260=[],tt2290=[],stand=[])
    def add(name,file,j,k):
        paths.append(file)
        p = _read(file)['points'][j]
        row = extract(p,k)
        assert row['goal']==ref.flight(p['windows'][k]['ticks'][0]['x'])[1]
        if row['x']:
            assert projection(row['x'])==ref.flight(row['x'])[1]
        panels[name].append(row)
    for c in _read(clock.early.ROOT/'cases.json')['cases']:
        if c['panel'] in panels:
            add(c['panel'],Path(c['file']),c['point'],c['leg'])
    for r in _read(STAND/'results.json')['roles']['all']['rows']:
        if r['k']:
            add('stand',STAND/'all/direct'/f"fixed-{r['i']:02}.json.gz",r['j'],r['k'])
    assert list(map(len,panels.values()))==[25,18,21]
    train = panels['tt2260']
    assert not {r['id'] for r in train}&{r['id'] for r in panels['tt2290']+panels['stand']}
    scores,runs = {},{}
    for name in ('tt2290','stand'):
        runs[name] = {k:stream(train,panels[name],k) for k in ROLES}
        scores[name] = {k:dict(first=grade(rows[:5]),later=grade(rows[5:]),all=grade(rows))
                        for k,rows in runs[name].items()}
    return dict(**assess(scores),scores=scores,runs=runs,train=train,
                pins={str(f):digest(f) for f in paths})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['chosen'],out['improved'])
    for k,d in out['scores'].items():
        for role,v in d.items():
            print(k,role,v['all'])

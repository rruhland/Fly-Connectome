"""CL1395. Estimate the next flight duration from public inputs at estimated impact."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import motion_window_score as data
from .motion_window_score import model, fork

ROOT = Path('artifacts/cl1395_return_time')
FILE = ROOT/'results.json'
TAPS = 6


def features(r,tape):
    if not r['update']:
        return
    tick,at,ratio = r['update']
    j = max(int(np.ceil(at)),tick)
    if j>=r['length'] or j<r.get('lock',0):
        return
    o = np.array(r['params'][111:114])
    history = np.vstack([np.tile(o,(TAPS+1,1)),tape[:j,1:4]])
    recent = np.diff(history[-(TAPS+1):],axis=0)[::-1]/8
    b = (model.body.feedback(r)-.45)/.32
    f = (r['incoming']-2.1)/.35
    s = (ratio-.64)/.10
    x = np.r_[1.,s,f,s*f,s*s,at-j,
              recent.mean(axis=1),recent@b/3,(history[-1]-o)/25,b]
    return j,x


def play(r):
    o = np.array(r['params'][111:114])
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    tape = np.array(r['commands'][0],float)
    u = v = np.zeros((1,3))
    time,ratio = r['time'],.55
    for j in range(r['lock'],r['length']):
        if r['update'] and j==r['update'][0]:
            _,time,ratio = r['update']
        h = time-j
        d = model.motor.change(model.W,h,ratio,r['incoming'],model.body.feedback(r),np.zeros(3),u,v) if h>=-10 else np.zeros_like(u)
        y = np.clip(u+model.demand(data.W,h,ratio,r['incoming'],.62,u,v,d),lo,hi)
        tape[j,1:4] = y+o
        u,v = y,y-u
    tape[r['length']:,1:4] = u+o
    return tape


def sample(test,r,rng):
    row,p,_,time,update,strength = model.body.practice.example(r,rng,'lively' if rng.random()<.68 else 'weak')
    # Include long follow-through in practice, never extend an evaluation expiry.
    length = min(len(row['commands'][0]),int(rng.integers(24,35)))
    a = model.body.feedback(row)
    if rng.random()<.2:
        a = np.array([.64,.64,.68])
    else:
        a = a+rng.normal(0,.04,3)
    row = dict(row,length=length,params=p,lock=0,time=time,update=update,response=a)
    tape = play(row)
    inputs = features(row,tape)
    if not inputs:
        return
    j,x = inputs
    trace = test(p,model.body.practice.pressure.internal(tape[None],p[111],strength))[0]
    if trace[2,3]<=0:
        return
    return x,30*trace[2,3]-p[107]-update[1]


def fit(test):
    rng = np.random.default_rng(139500)
    rows = model.motor.practice()
    pairs = [s for _ in range(7) for r in rows if (s:=sample(test,r,rng)) is not None]
    x,y = map(np.array,zip(*pairs))
    weights = {}
    for key,k in [('eyes',6),('all',x.shape[1])]:
        a = x[:,:k]
        w = np.linalg.solve(a.T@a+np.diag([0]+[2.]*(k-1)),a.T@y)
        weights[key] = w.tolist()
    return dict(training=[r['seed'] for r in rows],n=len(pairs),weights=weights)


def predict(w,x):
    return float(np.clip(x[:len(w)]@w,2.,11.))


def compare(r,models):
    assert r['seed'] not in models['training']
    valid = 'params' in r
    hits = r['checks'][0] if valid else []
    win = len(hits)>1 and hits[1][0]>.05 and hits[1][1]>=.045
    item = dict(seed=r['seed'],history=r['history'],mode=r['mode'],second=win,touch=len(hits)>2)
    if not valid:
        return item
    tape = np.array(r['commands'][0])
    x = features(r,tape)
    if x:
        j,f = x
        at = r['update'][1]
        item['forecast'] = {k:at+predict(w,f) for k,w in models['weights'].items()}
        item['j'] = j
        if len(hits)>2:
            t = item['actual'] = hits[2][3]*30-r['params'][107]
            item['lead'] = t-j
            item['error'] = {k:v-t for k,v in item['forecast'].items()}
            next_view = next((v for v in r['cues'] if v['n']==2),None)
            if next_view:
                item['vision'] = [t-next_view['j'],next_view['t']-t]
    return item


def summary(rows):
    compared = [r for r in rows if 'lead' in r]
    return dict(n=len(rows),touch=sum(r['touch'] for r in rows),n_pred=sum('forecast' in r for r in rows),
                matched=len(compared),lead=float(np.median([r['lead'] for r in compared])),
                early=sum(r['lead']>=2 for r in compared),
                mae={k:float(np.mean([abs(r['error'][k]) for r in compared])) for k in ('eyes','all')},
                late=sum('vision' in r and r['vision'][0]>=2 for r in compared))


def main():
    t = process_time()
    src = data.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    with fork.runtime() as test:
        d = fit(test)
    rows = [compare(r,d) for r in json.loads(data.DATA.read_text())['rows']]
    stats = {}
    for name in data.source.NAMES:
        for mode in data.source.BRANCHES:
            group = [r for r in rows if r['history']==name and r['mode']==mode]
            stats[name+'_'+mode] = {k:summary(v) for k,v in [('all',group),('powered',[r for r in group if r['second']])]}
    d.update(rows=rows,statistics=stats,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    FILE.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['n'],stats,d['cpu'])


if __name__=='__main__':
    main()

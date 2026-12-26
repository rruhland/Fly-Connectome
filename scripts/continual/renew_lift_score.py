"""CL1438. Branch the issued pitch commands with fixed observations and expiry."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import renew_lift as fit, spin_prefix as source
from .renew_lift import ROOT,MODEL,previous,fork

PANELS = {'cl1434':ROOT.parent/'cl1434_lively_surface','cl1420':ROOT.parent/'cl1420_as_placed'}
ORDER = ('original','reuse','learned')
STEP = 360/4096


class Clock:
    def __init__(self):
        self.seen = 0

    def read(self,t):
        if not t['choice']:
            return None
        e = t['effect']
        q = e['request']
        if not q or e['n']<2:
            return None
        h = 30*(q['time']-.5-t['obs']['now'])
        p = fit.period(-q['incoming'])
        if h<=0:
            self.seen = e['n']
        if not self.seen:
            return None
        return h+(p if self.seen==e['n'] else 0.),p


def act(r,trace,w):
    t = trace[r['cut']:][:r['length']]
    tape = np.array(r['commands'][0],float)
    read = Clock()
    clocks = [read.read(s) for s in t]
    o = np.array(r['params'][111:114])
    body = np.array(r['response'])
    start = next((i for i,c in enumerate(clocks) if c is not None),len(t))
    updated = fit.apply(w,tape,start,o,body,len(t),clocks.__getitem__)[0]
    reused = tape.copy()
    if start<len(t):
        u = tape[None,start-1,1:4]-o
        v = tape[None,start-1,1:4]-tape[None,start-2,1:4]
        for j in range(start,len(t)):
            h,p = clocks[j]
            ratio = t[j]['choice']['ratio']
            d = previous.model.motor.change(np.array([fit.POLICY['w']]),h,ratio,r['incoming'],body,
                                            np.zeros(3),u,v) if h>=-10 else np.zeros_like(u)
            change = previous.gradual(previous.fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
            y = np.clip(u+change,np.maximum(-34,-34-o),np.minimum(34,34-o))
            reused[j,1:4] = y+o
            u,v = y,y-u
        reused[len(t):,1:4] = u+o
    choices = np.array([tape,reused,updated])
    assert (choices[:,:start]==tape[:start]).all()
    assert np.max(abs(np.diff(choices,axis=1)))<=8
    assert np.max(abs(choices))<=34 and np.max(abs(choices-np.array(r['params'][110:115])))<=34
    return choices,start,clocks[start:]


def inspect(test,r,trace,w):
    u,start,clock = act(r,trace,w)
    out = test(r['params'],u)
    prior = r['checks'][0]
    np.testing.assert_allclose(out[0,out[0,:,3]>0],prior,rtol=0,atol=1.e-7)
    v,z = out[:,1:,:2].transpose(2,0,1)
    counts = [np.cumprod((v>.05)&(z>=mm/1000),axis=1).sum(1).tolist() for mm in range(35,56,5)]
    cost = previous.model.costs(u,(r,np.array(r['params'])))
    return dict(seed=r['seed'],start=start,clocks=clock,levels=counts,runs=counts[2],costs=cost.tolist(),
                contacts=out[:,:6].tolist())


def summarize(rows):
    stats = previous.screen.statistics(rows)
    runs = np.array([r['runs'] for r in rows])
    stats['longer'] = (runs>=4).sum(0).tolist()
    stats['losses'] = [[r['seed'] for r in rows if r['runs'][i]<r['runs'][0]] for i in (1,2)]
    stats['gains'] = [[r['seed'] for r in rows if r['runs'][i]>r['runs'][0]] for i in (1,2)]
    return stats


def main():
    start = process_time()
    fit_data = json.loads(MODEL.read_text())
    w = np.array([fit_data['w']])
    files = {Path(__file__),Path(source.__file__),MODEL,*map(Path,fit_data['pins'])}
    results = {}
    with fork.runtime() as test:
        for name,folder in PANELS.items():
            src = source.ROOT/(name+'.json')
            files.update({src,folder/'results.json'})
            active = json.loads(src.read_text())['rows']
            original = json.loads((folder/'results.json').read_text())['stats']['vision']
            rows = []
            for g in range(4):
                path = folder/'vision'/'local'/f'part-{g}.json.gz'
                files.add(path)
                with gzip.open(path) as f:
                    raw = json.load(f)[:8]
                for r,z in zip(active[8*g:8*g+8],raw,strict=True):
                    assert r['seed']==z['seed'] and r['seed'] not in fit_data['training']
                    row = inspect(test,r,z['trace'],w)
                    assert row['runs'][0]==original['runs'][str(r['seed'])]
                    rows.append(row)
            stats = summarize(rows)
            results[name] = dict(stats=stats,rows=rows)
            print(name,stats,flush=True)
    metrics = [a['stats'] for a in results.values()]
    gate = (all(a['pairs'][2]>=a['pairs'][0] for a in metrics)
            and sum(a['triples'][2]-a['triples'][0] for a in metrics)>=2)
    out = dict(order=ORDER,results=results,gate=gate,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(gate,out['cpu'])


if __name__=='__main__':
    main()

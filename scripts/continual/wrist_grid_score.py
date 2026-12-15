"""CL144. Physical opportunities and delayed optical measurement accuracy."""
from pathlib import Path
import numpy as np
from . import wrist_grid as job
from .wrist_grid import ROOT,ACTIONS,optical,_read,_write,digest


def load():
    files = {Path(__file__),Path(job.__file__),Path(optical.__file__),optical.ROOT/'results.json'}
    rows = []
    cpu = 0.
    for slot in range(4):
        p = ROOT/f'trial-{slot}.npz'
        meta = p.with_suffix('.json')
        files.update([p,meta])
        stamp = _read(meta)
        assert all(digest(k)==v for k,v in stamp['pins'].items())
        cpu += stamp['cpu']
        with np.load(p) as f:
            rows.append(dict(f))
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert len(set(map(tuple,d['index'])))==len(d['index'])==184
    x = d['forecast'][:,0]
    np.testing.assert_array_equal(ACTIONS[d['wide'],0],np.where(abs(x)>.25,np.sign(x),0))
    assert not ACTIONS[d['wide'],1].any()
    sort = np.lexsort(d['index'][:,::-1].T)
    return {k:v[sort] for k,v in d.items()},cpu,files


def summarize(d,mask):
    y = d['outcome'][mask]
    available = dict(contact=d['approach'][mask,:,18]==1.,legal=y[:,0],stable=y.all(1))
    def labels(a):
        return dict(stock=a[:,0],wide=a[np.arange(len(a)),d['wide'][mask]],
                    roll=a[:,ACTIONS[:,1]==0].any(1),flex=a[:,ACTIONS[:,0]==0].any(1),joint=a.any(1))
    values = {k:labels(a) for k,a in available.items()}
    opportunities = {k:{r:int(v.sum()) for r,v in a.items()} for k,a in values.items()}
    extra = {k:d['index'][mask][z['joint']&~z['wide']].tolist() for k,z in values.items()}
    return dict(n=int(mask.sum()),totals=opportunities,extra=extra,
                passed=all(len(extra[k])>=2 for k in ('legal','stable')))


def check(rows,cap,files):
    measured = []
    for r in rows:
        j,s,i,q,k = r['index']
        path = cap.source(j,s,i)
        files.add(path)
        p = _read(path)['points'][q]
        assert p['card']['id']==r['launch']
        w = p['windows'][k]
        raw = w.get('outgoing',[])
        first = r['optical']
        later = optical.project(raw[4][1]) if len(raw)>=5 else None
        if first is not None:
            assert optical.project(raw[0][1])==first
        err = None
        if first and later and r['actual']:
            err = np.abs(np.array([first[:2],later[:2]])-r['actual'][:2]).tolist()
        measured.append(dict(index=r['index'],hit=r['hit'],paid=r['paid'],first=first,fifth=later,error=err))
    def group(pool):
        return [sum(r['first'] is not None for r in pool),sum(r['fifth'] is not None for r in pool),len(pool)]
    fault = group([r for r in measured if r['hit'] and not r['paid']])
    win = group([r for r in measured if r['paid']])
    errors = np.array([r['error'] for r in measured if r['error'] is not None])
    med,q = np.percentile(errors,[50,90],axis=0)
    return dict(fault=fault,win=win,n=len(errors),median=med.tolist(),p90=q.tolist(),records=measured,
                passed=bool(fault[1]*2>=fault[2] and (q[1]<q[0]).all()))


def report():
    d,cpu,files = load()
    earlier = _read(optical.ROOT/'results.json')
    assert all(digest(k)==v for k,v in earlier['pins'].items())
    panels = {}
    for i,(name,cap) in enumerate((('earlier',optical.old),('stock',optical.new))):
        ix = d['index'][:,0]==i
        f = d['first']
        earned = d['index'][:,-1]>0
        rows = earlier['panels'][name]['rows']
        np.testing.assert_array_equal(d['index'][ix,1:],[r['index'] for r in rows])
        np.testing.assert_array_equal(d['outcome'][ix,0,0],[r['paid'] for r in rows])
        panels[name] = dict(first=summarize(d,ix&f),earned=summarize(d,ix&earned),
                            serve=summarize(d,ix&~f&~earned),camera=check(rows,cap,files))
    return dict(panels=panels,cpu=cpu,
                passed={k:all(v[k]['passed'] for v in panels.values()) for k in ('first','earned','camera')},
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['passed'])
    for name,p in out['panels'].items():
        for k in ('first','earned','serve'):
            print(name,k,p[k]['n'],p[k]['totals'])
        print({k:v for k,v in p['camera'].items() if k!='records'})

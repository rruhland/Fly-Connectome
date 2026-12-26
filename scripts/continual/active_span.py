"""CL1384. Causal effect of issuing a longer prefix of the original movement."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import release_leverage as base
from .release_leverage import laws,choice

ROOT = Path('artifacts/cl1384_active_span')


def prefixes(r):
    original = np.array(r['commands'][0])
    first,stop = r['lock'],r['length']
    assert 0<first<stop<=len(original)
    cut = np.arange(first,stop+1)
    u = original[np.minimum(np.arange(len(original)),cut[:,None]-1)]
    assert (u[0]==r['params'][110:115]).all()
    assert (u[-1]==original).all()
    assert abs(u).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    return u


def replay(r,test):
    actions = prefixes(r)
    out = test(r['params'],actions)
    # Motion after cut cannot change an earlier impact. The height of the
    # following peak can still depend on a later contact.
    original = np.asarray(r['checks'][0])
    np.testing.assert_allclose(out[-1,:len(original)],original,atol=1.e-7,rtol=0.)
    times = (r['params'][107]+r['lock']+np.arange(len(actions)))/30
    mask = (out[-1,:,3]>0)&(out[-1,:,3]<times[:,None]-1.e-9)
    np.testing.assert_array_equal(out[mask][:,[0,2,3,4]],np.broadcast_to(out[-1],out.shape)[mask][:,[0,2,3,4]])
    runs = laws.power(out)
    revision = r['update'][0]-r['lock'] if r['update'] else None
    stable = int(np.flatnonzero(runs!=runs[-1]).max(initial=-1)+1)
    return dict(seed=r['seed'],level=r['level'],group=r['group'],revision=revision,
                stable=stable,runs=runs.tolist(),hits=out[:,:4].tolist())


def summarize(rows):
    table = {}
    for k in [0,2,4,6,8,10,12,14,16,18,'revision','full']:
        def index(r):
            if k=='revision':
                return r['revision'] if r['revision'] is not None else -1
            return min(k,len(r['hits'])-1) if isinstance(k,int) else -1
        hits = np.array([r['hits'][index(r)] for r in rows])
        full = np.array([r['runs'][-1] for r in rows])
        runs = laws.power(hits)
        table[k] = dict(hits=int(runs.sum()),second=int((runs>=1).sum()),pair=int((runs>=2).sum()),
                        gained=int(np.maximum(0,runs-full).sum()),lost=int(np.maximum(0,full-runs).sum()),
                        contact=(hits[:,1:3,3]>0).sum(0).tolist(),
                        rise=np.median(1000*hits[:,1:3,1],0).tolist(),
                        radius=[float(np.median(1000*x[x[:,3]>0,2])) if (x[:,3]>0).any() else None
                                for x in hits[:,1:3].transpose(1,0,2)])
    active = [r for r in rows if r['runs'][-1]]
    return dict(table=table,latest=max(r['stable'] for r in rows),
                stable=float(np.median([r['stable'] for r in active])) if active else None,
                upward=sum(r['hits'][-1][1][1]>r['hits'][0][1][1] for r in rows),
                unchanged=sum(r['hits'][-1][1][1]==r['hits'][0][1][1] for r in rows),
                difference=1000*float(np.median([r['hits'][-1][1][1]-r['hits'][0][1][1] for r in rows])),
                revised=sum(r['revision'] is not None for r in rows))


def main():
    t = process_time()
    src = base.ROOT/'results.json'
    files = {src,Path(__file__),ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    panels = {}
    with ExitStack() as stack:
        tests = {laws.DELTA[k]:fn for k,fn in laws.plants(stack).items()}
        for name,group in [('short',laws.packets()),('changed',json.loads(choice.DATA.read_text())['rows'])]:
            rows = [replay(r,tests[r.get('delta',0)]) for r in group if 'params' in r]
            assert len(rows)==31
            s = summarize(rows)
            panels[name] = dict(rows=rows,stats=s)
            print(name,{k:v for k,v in s.items() if k!='table'})
            for k,v in s['table'].items():
                print(k,v['hits'],v['pair'],v['contact'],np.round(v['rise'],1),v['gained'],v['lost'])
    d = dict(panels=panels,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

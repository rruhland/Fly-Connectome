"""CL1409. Diagnostic branches, preserving original camera decisions and expiry."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import edge_axis as source, return_drive as model
from .edge_axis import play,fork

ROOT = Path('artifacts/cl1409_handle_authority')
JOBS = ('start','two','revision','second')
AXES = dict(pitch=[1,2,3],base=[0],roll=[4])
OFFSETS = np.r_[0,np.arange(2,17,2),np.arange(-2,-17,-2)]


def edit(r,k,axis,offsets=OFFSETS):
    u = np.array(r['commands'][0],float)
    out = np.broadcast_to(u,(len(offsets),*u.shape)).copy()
    o = np.array(r['params'][110:115])[axis]
    low,high = np.maximum(-34,o-34),np.minimum(34,o+34)
    t = r['length']
    if k<t:
        v = out[:,k-1,axis]
        for j in range(k,t):
            shift = np.clip(offsets,-4*(j-k+1),4*(j-k+1))[:,None]
            target = np.clip(u[j,axis]+shift,low,high)
            v = np.clip(target,v-8,v+8)
            out[:,j,axis] = v
        for i,m in enumerate(axis):
            out[:,t:,m] = v[:,i,None]
    assert abs(out).max()<=34 and abs(out-np.array(r['params'][110:115])).max()<=34
    assert abs(np.diff(out,axis=1)).max()<=8
    np.testing.assert_array_equal(out[0],u)
    return out


def probe(test,r):
    change = r['update'][0] if r['update'] else r['length']
    times = [r['lock'],r['lock']+2,change,r.get('decision',r['length'])]
    controls = np.concatenate([edit(r,k,a) for k in times for a in AXES.values()])
    h = test(r['params'],controls)
    n = model.base.power(h)
    shape = (len(times),len(AXES),-1)
    base = n[0]+1
    touches = (h[:,base,3]>0)&(n>=base-1)
    rad = np.where(touches,h[:,base,2]*1000,1000.)
    return dict(seed=r['seed'],name=r['history'],times=times,runs=n.reshape(shape).tolist(),
                cost=model.costs(controls,(r,np.array(r["params"]))).reshape(*shape,3).tolist(),
                touch=touches.reshape(shape).tolist(),mm=rad.reshape(shape).tolist())


def summarize(rows,meta):
    runs = np.array([r['runs'] for r in rows])
    n = runs.max(axis=3)
    base = runs[:,0,0,0]
    assert base.tolist()==[meta[r['seed']]['runs'] for r in rows]
    edge = np.array([meta[r['seed']]['reason']=='handle' for r in rows])
    touch = np.array([r['touch'] for r in rows])
    rad = np.array([r['mm'] for r in rows])
    cost = np.array([r['cost'] for r in rows])
    # Among the best powered counts prefer the least pitch acceleration.
    idx = np.argmin(np.where(runs==n[...,None],cost[...,0],np.inf),axis=3)
    best = np.take_along_axis(cost,idx[...,None,None],axis=3).squeeze(3)
    return dict(cost=best.mean(0).tolist(),base_cost=cost[:,0,0,0].mean(0).tolist(),
                original=int(base.sum()),offers=len(rows),edge=int(edge.sum()),best=n.sum(0).tolist(),
                better=(n>base[:,None,None]).sum(0).tolist(),recovered=touch[edge].any(3).sum(0).tolist(),
                inside=(rad[edge].min(3)<60).sum(0).tolist(),
                powered=(n[edge]>base[edge,None,None]).sum(0).tolist())


def main():
    t = process_time()
    src = source.ROOT/'results.json'
    d = json.loads(src.read_text())
    files = {Path(__file__),src,ROOT/'PROTOCOL.md',*map(Path,d['pins'])}
    meta = {x['seed']:x for x in d['rows']}
    with fork.runtime() as test:
        rows = [probe(test,r) for r,_ in source.load() if 'params' in r]
    stats = {k:summarize([r for r in rows if r['name']==k],meta) for k in play.GROUPS}
    result = dict(jobs=JOBS,axes=list(AXES),offsets=OFFSETS.tolist(),rows=rows,stats=stats,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    print(stats,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

"""CL1394. Interventions after contact are diagnostics only."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import motion_window as source, return_drive as model
from .motion_window import ROOT,DATA,fork

MODES = ('original','hold','later','early')
W = np.array(json.loads(model.MODEL.read_text())['w'])[None]


def after(r,k):
    p = np.array(r['params'])
    o = p[111:114]
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    base = np.asarray(r['commands'][0],float)
    out = np.tile(base,(len(MODES),1,1))
    u = v = np.zeros((len(MODES),3))
    time,ratio = r['time'],.55
    for j in range(r['lock'],r['length']):
        if r['update'] and j==r['update'][0]:
            _,time,ratio = r['update']
        h = time-j
        d = model.motor.change(model.W,h,ratio,r['incoming'],np.array(r['response']),np.zeros(3),u,v) if h>=-10 else np.zeros_like(u)
        phase = h+(np.array([0.,0.,3.,-3.]) if j>=k else 0.)
        a = model.demand(W,phase,ratio,r['incoming'],.62,u,v,d)
        if j>=k:
            a[1] = 0.
        y = np.clip(u+a,lo,hi)
        out[:,j,1:4] = y+o
        u,v = y,y-u
    out[:,r['length']:,1:4] = (u+o)[:,None]
    np.testing.assert_array_equal(out[0],base,err_msg=str(r['seed']))
    assert (out[:,:k]==base[:k]).all()
    return out


def probe(test,r):
    hits = r['checks'][0]
    at = r['params'][107]
    k = min(r['length'],int(np.ceil(hits[1][3]*30-at-1.e-8))) if len(hits)>=2 else r['length']
    actions = after(r,k)
    out = test(r['params'],actions)
    assert np.all(out[:,:2,[0,2,3,4]]==out[:1,:2,[0,2,3,4]])
    q = actions[0,k-1,1:4]
    travel = q-np.maximum(-34,np.array(r['params'][111:114])-34)
    second = len(hits)>=2 and hits[1][0]>.05 and hits[1][1]>=.045
    cue = next((x for x in r['cues'] if x['n']==2),None)
    again = next((x for x in r['cues'] if x['n']==3),None)
    def timing(c,i):
        if c is None or len(hits)<=i:
            return None
        arrival = hits[i][3]*30-at
        return [arrival-c['j'],c['t']-arrival]
    return dict(seed=r['seed'],level=r['level'],group=r['group'],offer=r['offer'],travel=travel.tolist(),
                k=k,second=second,cue=cue,third=timing(cue,2),fourth=timing(again,3),
                runs=model.base.power(out).tolist(),hits=out[:,:4].tolist())


def summarize(rows):
    active = [r for r in rows if r['second']]
    results = {}
    for group,batch,index in [('third',active,2),('fourth',[r for r in active if r['runs'][0]>=2],3)]:
        hits = [r for r in batch if r['hits'][0][index][3]>0]
        timing = [r[group] for r in batch if r[group]]
        results[group] = dict(n=len(batch),touch=len(hits),seen=len(timing),
                              early=sum(a>=2 for a,b in timing),lead=float(np.median([a for a,b in timing])) if timing else None,
                              error=float(np.median([abs(b) for a,b in timing])) if timing else None)
    out = np.array([r['hits'] for r in active])
    left = np.array([r['travel'] for r in active])
    results.update(hits=np.sum([r['runs'] for r in rows],axis=0).tolist(),
                   margin=np.percentile(left.mean(axis=1),[25,50,75]).tolist(),
                   full=int((left.min(1)==0).sum()),limited=int((left.mean(1)<8).sum()),
                   rise=(out[:,:,2,1].mean(axis=0)*1000).tolist(),
                   radius=[float(np.median(a[a[:,3]>0,2])*1000) for a in out[:,:,2].transpose(1,0,2)])
    return results


def main():
    t = process_time()
    data = json.loads(DATA.read_text())
    files = {DATA,ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__),model.MODEL}
    for p in (source.local.ROOT,source.fresh.ROOT):
        src = p/'results.json'
        files.update([src,*map(Path,json.loads(src.read_text())['pins'])])
    groups = {}
    with fork.runtime() as test:
        for name in source.NAMES:
            for mode in source.BRANCHES:
                items = [r for r in data['rows'] if r['mode']==mode and r['history']==name]
                rows = [probe(test,r) for r in items if 'params' in r]
                assert len(items)==32 and len(rows)==31
                s = summarize(rows)
                groups[name+'_'+mode] = dict(stats=s,rows=rows)
                print(name,mode,s)
    d = dict(groups=groups,order=MODES,cpu=data['cpu']+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

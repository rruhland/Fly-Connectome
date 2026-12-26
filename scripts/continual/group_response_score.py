"""CL1382. Paired fixed-history replay with supplied response knowledge."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from .group_response import ROOT,MODEL,feedback,effective,practice,source,changed,response
from .motion_delay import SHIFTS

ORDER = ('previous','joint','group')


def main():
    t = process_time()
    data = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,data['pins'])}
    old = json.loads(practice.MODEL.read_text())['models']['weak']['w']
    w = np.array([[*old,*np.zeros(10)],*[data['models'][k]['w'] for k in ORDER[1:]]])
    rows = []
    with source.fork.runtime() as test:
        for r in source.packets():
            assert r['seed'] not in data['training']
            a = feedback(r)
            for lag in SHIFTS:
                p = changed(r['params'],lag)
                d = response(p)-response(r['params'])
                alternatives = dict(matched=a+d,original=a,reversed=a-d,pooled=np.full(3,(a+d).mean()))
                for name,x in alternatives.items():
                    u = source.actions(dict(r,response=x),effective(w,x))
                    if name=='original':
                        end = r['lock']+r['ticks']
                        np.testing.assert_array_equal(u[0,:end],r['commands'][0][:end])
                    hits = source.power(test(p,u))
                    v = np.diff(u[:,:,:],axis=1,prepend=np.broadcast_to(p[110:115],(len(u),1,5)))
                    rough = np.square(np.diff(v[:,r['lock']:r['lock']+20,1:4],axis=1,prepend=np.zeros((len(u),1,3)))).mean(axis=(1,2))
                    rows.append(dict(seed=r['seed'],group=r['group'],lag=lag,mode=name,level=r['level'],
                                     runs=hits.tolist(),rough=rough.tolist()))
    stats = {}
    for k in ('matched','original','reversed','pooled'):
        stats[k] = {}
        for lag in [*SHIFTS,'all','low','high']:
            group = [r for r in rows if r['mode']==k and
                     (lag=='all' or r['lag']==lag or lag==('low' if r['level']<.6 else 'high'))]
            s = stats[k][lag] = source.counts([r['runs'] for r in group])
            s['rough'] = np.mean([r['rough'] for r in group],0).tolist()
            if k=='matched' or lag=='all':
                print(k,lag,s['hits'],s['pairs'],np.round(s['rough'],2))
    d = dict(order=ORDER,rows=rows,stats=stats,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

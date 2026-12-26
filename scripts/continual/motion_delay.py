"""CL1381. Is an identifiable response lag relevant to the policy? Simulation only."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import speed_loss as source, strike_phase as phase

ROOT = Path('artifacts/cl1381_motion_delay')
SHIFTS = [-1.,-.5,0.,.5,1.]
ORDER = ['original','body','phase','both','wrong','half','early','late']


def changed(p,lag):
    out = np.array(p,float)
    rows = out[31:58].reshape(3,9)
    for row in rows:
        row[:8] = np.interp(np.arange(1,9)-lag,np.arange(10),np.r_[0.,row])
    return out


def response(p):
    return np.array(p[31:58]).reshape(3,9)[:,1:3]@[.96,.04]


def choices(r,w,lag):
    p = changed(r['params'],lag)
    a = response(p)-response(r['params'])
    rows = []
    for change,shifts in [(False,[0.,-lag]),(True,[0.,-lag,lag,-lag/2])]:
        q = dict(r,response=np.asarray(r['response'])+change*a)
        timing = [[v,v] for v in shifts]
        if change:
            timing.extend([[-lag,0.],[0.,-lag]])
        rows.extend(phase.commands(q,w,np.array(timing)))
    u = np.array(rows)[[0,2,1,3,4,5,6,7]]
    end = r['lock']+r['ticks']
    np.testing.assert_array_equal(u[0,:end],r['commands'][0][:end])
    assert abs(u).max()<=34 and abs(u-p[110:115]).max()<=34
    assert abs(np.diff(u,axis=1,prepend=np.broadcast_to(p[110:115],(len(u),1,5)))).max()<=8
    if not lag:
        assert np.all(u==u[:1])
    return p,u


def main():
    start = process_time()
    src = ROOT.parent/'cl1380_release_leverage/results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,Path(phase.__file__),*map(Path,json.loads(src.read_text())['pins'])}
    w = np.array(json.loads(source.practice.MODEL.read_text())['models']['weak']['w'])
    rows = []
    with source.fork.runtime() as test:
        for r in source.packets():
            for lag in SHIFTS:
                p,u = choices(r,w,lag)
                out = test(p,u)
                rows.append(dict(seed=r['seed'],room=r['group'],level=r['level'],lag=lag,
                                 runs=source.power(out).tolist(),hits=out[:,:3].tolist()))
    stats = {}
    for k in [*SHIFTS,'all','low','high']:
        batch = [r for r in rows if k=='all' or r['lag']==k or k==('low' if r['level']<.6 else 'high')]
        stats[k] = s = source.counts([r['runs'] for r in batch])
        print(k,s['hits'],s['pairs'])
    d = dict(order=ORDER,stats=stats,rows=rows,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

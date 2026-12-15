"""CL083. Test the relationship of nominal contact position to held perturbations."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import stand,contact_band as band,payload
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl083_margin')
PLAN = ROOT/'PROTOCOL.md'
W = band.policy.w
SOURCES = (W.transfer.memory.DATA,W.transfer.DATA)
FILES = tuple(ROOT/f'practice-{k}.npz' for k in range(2))


def run(k):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt2052_policy_transfer as other
    data = SOURCES[k]
    meta = data.with_name('cases.json')
    assert all(digest(p)==h for p,h in _read(meta)['pins'].items())
    entries = W.base.ROOT/'cases.json'
    rows = _read(entries)['rows']
    files = {Path(o.__file__) for o in (stand,band,band.policy,W.transfer.t,s,s.D,s.A,other,payload)}
    files.update([PLAN,Path(__file__),FILES[k],data,meta,entries])
    with np.load(data) as f:
        source = dict(f)
    affinity = os.sched_getaffinity(0)
    a,m,sim,stock = stand.setup(s)
    os.sched_setaffinity(0,affinity)
    groups = payload.groups(s,other,m)
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i in np.unique(source['index'][source['win']]):
            r,pt,window,c,latch = groups[i]
            assert rows[i]['prefix']==r['prefix']
            tick = window['ticks'][0]
            d = stand.relocate(a,c)
            stand.verify(a,stock,c,d)
            ix = np.flatnonzero((source['index']==i)&source['win'])
            t = source['target'][ix]
            v = np.c_[t[:,7:12],source['rate'][ix],60*t[:,0]]
            u = band.policy.motion(tick['ref'],m.limits,v)
            trials = []
            for dz in band.SHIFTS:
                cut = s.A.shifted(a,d,dz) if dz else d
                out = s.D.score(a,sim,cut,latch,u)
                trials.append(dict(win=out['legal'].astype(bool),approach=out['approach'],
                                   departure=out['exit'],landing=out['landing']))
            block = {name:np.stack([z[name] for z in trials],axis=1) for name in trials[0]}
            assert block['win'][:,4].all()
            np.testing.assert_array_equal(block['win'][:,[0,8]],source['stress'][ix])
            np.testing.assert_allclose(block['approach'][:,4],source['approach'][ix],atol=1.e-10,rtol=0.)
            records.append(dict(row=ix,index=source['index'][ix],**block))
            print(i,len(ix),round(process_time()-start,1),flush=True)
    np.savez_compressed(FILES[k],**{name:np.concatenate([e[name] for e in records]) for name in records[0]})
    _write(FILES[k].with_suffix('.json'),dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


if __name__=='__main__':
    run(int(sys.argv[1]))

"""CL245. Verify the matched actions and count recoverable changed-mount shots."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tool_contrast as job
from .tool_contrast import SHIFTS, ROOT, _read, _write, digest


def load(files):
    data = []
    cpu = 0.
    for slot,step in enumerate((*SHIFTS,0)):
        path = ROOT/f'trial-{slot}.npz'
        d = job.native.checked(path,files)
        info = _read(path.with_suffix('.json'))
        assert info['step']==step
        cpu += info['cpu']
        assert np.array_equal(d['award']!=0,d['outcome'][:,:,0])
        if slot in (1,2):
            for name in ('index','launch','group','source','forecast','u'):
                np.testing.assert_array_equal(d[name],data[0][name])
        data.append(d)
    train = data.pop()
    assert not set(train['launch']) & set(data[0]['launch'])
    assert len(train['index'])==103 and len(data[0]['index'])==52
    assert not set(data[0]['launch'][data[0]['group']==0]) & set(data[0]['launch'][data[0]['group']==1])
    return data,train,cpu


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    tests,train,cpu = load(files)
    panels = []
    for g in (0,1):
        ix = tests[0]['group']==g
        launch = tests[0]['launch'][ix]
        info = []
        for d,step in zip(tests,SHIFTS,strict=True):
            y = d['outcome'][ix]
            a = y[:,0,0]
            c = y[:,SHIFTS.index(-step),0]
            info.append(dict(step=step,legal=y[:,:,0].sum(0).tolist(),stable=y.all(2).sum(0).tolist(),
                             valid=int(d['valid'][ix].sum()),saved=launch[c&~a].tolist(),
                             lost=launch[a&~c].tolist(),gain=int(c.sum()-a.sum()),
                             stable_gain=int(y[:,SHIFTS.index(-step)].all(1).sum()-y[:,0].all(1).sum())))
        panels.append(dict(n=int(ix.sum()),launches=len(set(launch)),rows=info))
    passed = all(min(p['rows'][j]['gain'] for p in panels)>=3 and
                 sum(p['rows'][j]['stable_gain'] for p in panels)>0 for j in (1,2))
    return dict(advance=passed,panels=panels,practice_valid=int(train['valid'].sum()),
                practice_counts=[(train['award']==k).sum(0).tolist() for k in (-1,0,1)],
                branches=sum(int(d['branches'].sum()) for d in (*tests,train)),cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})

"""CL208. Test need for adaptation before introducing a learner."""
from pathlib import Path
import numpy as np
from . import wrist_scale_trials as trial
from .wrist_scale_trials import ROOT,DATA,digest,_read,_write


def score(y,index):
    g = y[:,1:]
    matched = np.stack((g[:,0,1],g[:,1,2]),axis=1)
    available = g.any(2).all(1)
    conflict = available&~g.all(1).any(1)
    fixed = g.sum((0,1))
    return dict(counts=y.sum(0).tolist(),fixed=fixed.tolist(),informed=int(matched.sum()),
                gain=int((matched&~g[:,:,0]).sum()),lost=int((~matched&g[:,:,0]).sum()),
                advantage=int(matched.sum()-fixed.max()),conflict=index[conflict].tolist(),
                possible=int(available.sum()))


def report():
    path = ROOT/'checks.json'
    checks = _read(path)
    assert all(digest(k)==v for k,v in checks['pins'].items())
    with np.load(DATA) as z:
        y = z['outcome']
        assert len(np.unique(z['launch']))==len(y)==24
        assert max(abs(z['physical']).max(),abs(z['public']).max())<=.80000001
        assert (y[:,:,0,0]<=z['hit'][:,:,0]).all()
        result = dict(legal=score(y[...,0],z['index']),stable=score(y.all(-1),z['index']),
                      n=int(y[...,0].size+2*y[...,0].sum()))
    stable = result['stable']
    files = [Path(__file__),DATA,path,Path(trial.__file__)]
    return dict(**result,advance=stable['advantage']>=2 and bool(stable['conflict']),
                cpu=checks['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r)

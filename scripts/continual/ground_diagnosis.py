"""CL281. Use known practice geometry only to diagnose recognition errors."""
from pathlib import Path
from time import process_time
import numpy as np
from . import ground_score as trial
from .ground_score import ROOT,learner,digest,_read,_write


def report():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),ROOT/'results.json'}
    p,x,y,f,z,_,_,_ = trial.load(files)
    a,b = x[:,:,3],z[:,:,3]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    distance = (b[:,:,None,None]-a)/learner.WIDTH
    neighbors = np.exp(-.5*distance**2).sum(axis=2)
    known = np.argmax(neighbors,axis=2)
    ll = np.stack([np.log(p.predict(v,'relative')[0][:,s+1]).T for s,v in zip(y,f,strict=True)])
    return dict(known=(known==np.arange(3)).sum(0).tolist(),likelihood=ll.mean(0).tolist(),
                quantiles=[np.quantile(values,[.1,.5,.9],axis=0).tolist() for values in (a,b)],
                cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    _write(ROOT/'diagnosis.json',report())

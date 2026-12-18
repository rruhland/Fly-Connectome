"""CL589. Audit launch overlap and estimate cross-skill errors."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import vertical_scope as job
from .vertical_scope import ROOT,motor,compare
from .intention_contrast import worker,digest


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    path = motor.source.split.DATA
    source = path.with_name('checks.json')
    assert worker._read(source)['pins'][str(path)]==digest(path)
    files = {Path(__file__),Path(job.__file__),Path(motor.__file__),path,source,ROOT/'PROTOCOL.md'}
    groups = {}
    with np.load(path) as z:
        slope = motor.fit(z,'success')
        ids = z['launch']
        training = set(ids[(z['a']<=2)&z['won']])
        for i,key in enumerate(('stock','later','sweep','grip87','grip88')):
            mask = (z['a']==i)&z['won']
            shared = sorted(map(int,set(ids[mask])&training)) if i>=3 else []
            mask &= ~np.isin(ids,shared)
            pairs = np.column_stack([z['incoming'][mask,2],z['velocity'][mask,2]])
            groups[key] = dict(compare(pairs,slope),overlap=shared)
    rows = job.recent(files)
    shared = sorted(map(int,{v['id'] for v in rows}&training))
    def sample(lo,hi):
        return compare([(v['x'],v['y']) for v in rows if lo<=v['game']<hi and v['id'] not in training],slope)
    curve = [sample(0,i) for i in range(1,25)]
    groups.update(recent=dict(curve[-1],overlap=shared),early=sample(0,12),late=sample(12,24))
    passed = all(groups[k]['passed'] for k in ('grip87','grip88','recent','early','late'))
    cpu = process_time()-start
    print(groups,passed,cpu)
    worker._write(ROOT/'results.json',dict(slope=slope,groups=groups,curve=curve,rows=rows,passed=passed,cpu=cpu,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

"""CL585. Per-view coverage in the original release windows."""
from pathlib import Path
import sys
from time import process_time
import json
import numpy as np
from . import partial_rays_score as fixture,view_check as job
from .partial_rays_score import prior,shadow

ROOT = Path('artifacts/cl585_view_check')


def report(roots):
    assert len(roots)==2
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(fixture.__file__),
             Path(prior.__file__),fixture.ROOT/'results.json',Path(prior.queue.vision.vision.__file__)}
    start = process_time()
    rows = []
    for i in range(6):
        if i<2:
            args = prior.inputs(roots[i],i,files)
            rgb = [np.load(roots[i]/r['file'],allow_pickle=False) for r in args[1]]
        else:
            args,rgb = fixture.prefix(i-2,files)
        signals = [job.detect(pair) for pair in rgb[:8]]
        assert signals==[[a is not None,b is not None] for _,a,b,_ in args[-1][:8]]
        row = dict(index=i,early=job.table(signals[:4],True),later=job.table(signals[4:],True),signals=signals)
        rows.append(row)
        print(i,signals,flush=True)
    result = dict(rows=rows,cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])

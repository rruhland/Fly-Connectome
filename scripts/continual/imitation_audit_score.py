"""CL579. Verify the intermediate awards for each complete action pair."""
from pathlib import Path
import numpy as np
from . import imitation_audit as trial
from .imitation_audit import ROOT,worker,digest


def report():
    rows = []
    files = {Path(__file__),Path(trial.__file__),trial.prior.ROOT/'results.json'}
    cpu = 0.
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows.extend(d['rows'])
        cpu += d['cpu']
    assert len(rows)==93 and len({(r['id'],r['leg']) for r in rows})==93
    paid = np.array([r['award'] for r in rows])
    stable = paid.all(axis=2)
    totals = paid.sum(0)
    assert totals[:,0].tolist()==[69,73] and paid[:,:,:3].all(2).sum(0).tolist()==[64,65]
    delta = stable[:,1].astype(int)-stable[:,0]
    lost = [r for r,x in zip(rows,delta) if x<0]
    saved = [r for r,x in zip(rows,delta) if x>0]
    openings = sum(not r['leg'] for r in lost)
    passed = bool(delta.sum()>=0 and np.all(totals[1,3:]>=totals[0,3:]) and openings<=1)
    result = dict(cpu=cpu,totals=totals.tolist(),stable=stable.sum(0).tolist(),
        saves=len(saved),lost=len(lost),opening_losses=openings,passed=passed)
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

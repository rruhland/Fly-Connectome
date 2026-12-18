"""CL577. Reproduce held-launch fits and count both rescues and displacements."""
from pathlib import Path
import sys
import numpy as np
from . import margin_readout as job,return_memory_score as compare
from .margin_readout import ROOT,ROLES,worker,cuts,digest,engine


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__),Path(compare.__file__)}
    bank = job.Bank(files)
    limits = engine.motor.Motor(False).limits
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for case,row in zip(cuts.cases(slot,files),d['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            moves,z = bank.issue(p,t,r,limits)
            np.testing.assert_array_equal(row['u'],moves)
            out = row['outcomes']
            engine.check(p,j,out[0])
            rows.append(dict(id=row['id'],leg=j,game=int(s['index'][0]),legal=[bool(v['side']) for v in out],
                             hit=[v['hit'] for v in out],stable=[v['stable'] for v in out],z=z.tolist(),
                             changed=[bool(np.any(u!=moves[0])) for u in moves]))
    assert len(rows)==93 and len(bank.models)==24
    totals = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('hit','legal','stable','changed')}
    assert totals['legal'][0]==69 and totals['stable'][0]==64
    diff = {k:compare.compare(rows,1,i) for i,k in enumerate(ROLES) if i!=1}
    ref = diff['rolling']
    halves = [sum(int(r['stable'][1])-int(r['stable'][0]) for r in rows if r['game']//12==i) for i in range(2)]
    lost = sum(not r['leg'] and r['legal'][0] and not r['legal'][1] for r in rows)
    passed = (min(halves+ref['halves'])>0 and ref['displaced']<=1 and not lost and
              min(v['delta'] for v in diff.values())>0)
    result = dict(roles=ROLES,totals=totals,eligible=len(bank.rows),stable_halves=halves,lost_openings=lost,
                  cpu=cpu,passed=passed,differences=diff)
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

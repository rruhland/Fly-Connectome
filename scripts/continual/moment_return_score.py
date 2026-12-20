"""CL646. Score paired consequences of writing first-drop experience."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as audit, moment_return as job
from .moment_return import ROOT,ROLES,table
from .bridge_score import check,stats,engine,pins,cuts,worker,digest


def summarize(rows):
    result = stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    for j,k in enumerate(ROLES):
        y = a[:,j,0]
        result[k].update(saved_frozen=int((y&~a[:,1,0]).sum()),displaced_frozen=int((~y&a[:,1,0]).sum()),
            changed=int(sum(r['difference'][j]>1.e-6 for r in rows)))
    return result


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK,
             table.ROOT/'results.json',ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        old = table.ROOT/f'case-{slot}.json.gz'
        files.update((path,old))
        d,previous = worker._read(path),worker._read(old)
        assert all(digest(k)==v for g in (d,previous) for k,v in g['pins'].items())
        model = job.Return(files,limits,slot)
        cpu += d['cpu']
        for row,case,past in zip(d['rows'],cuts.cases(slot,files),previous['rows'],strict=True):
            assert row['slot']==slot and row['key']==past['key']
            for field in ('u','q','steps','awards'):
                np.testing.assert_array_equal(row[field][:2],[past[field][i] for i in (0,2)])
            r = check(row,case,train,limits,model)
            r['difference'] = [float(np.max(abs(np.subtract(u[:min(n,row['steps'][1])],
                                            row['u'][1][:min(n,row['steps'][1])]))))
                               for u,n in zip(row['u'],row['steps'],strict=True)]
            rows.append(r)
    result = summarize(rows)
    assert len(rows)==93 and result['frozen']['legal']==60
    print(result)
    worker._write(ROOT/'retention.json',dict(rows=rows,result=result,
        drops=[summarize([r for r in rows if r['slot']==k]) for k in range(4)],
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

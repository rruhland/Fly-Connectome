"""CL655. Test both the prediction of optical effects and the use of errors."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as audit,velocity_lessons as job
from .velocity_lessons import ROOT,ROLES,prior
from .bridge_score import check,stats,engine,pins,cuts,worker,digest


def forecast(model):
    x = model.differences[np.arange(len(model.groups)),model.duration].reshape(len(model.groups),-1)
    y = model.dv
    prediction = np.zeros_like(y)
    for group in np.unique(model.groups):
        train = model.groups!=group
        design = x[train]
        beta = np.linalg.solve(design.T@design+np.eye(x.shape[1]),design.T@y[train])
        prediction[~train] = x[~train]@beta
    err = lambda z:float(np.linalg.norm(z,axis=1).mean())
    return dict(groups=len(np.unique(model.groups)),pairs=len(y),error=err(y-prediction),null=err(y),
                readable=len(model.cues),wins=int(model.won.sum()),nonzero=int(model.correct.any(axis=1).sum()))


def measures(rows):
    result = stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    first = np.array([r['game']<12 for r in rows])
    for i,k in enumerate(ROLES):
        d = a[:,i,0].astype(int)-a[:,1,0]
        result[k].update(halves=[int(d[f].sum()) for f in (first,~first)],
            saved=int((d>0).sum()),displaced=int((d<0).sum()),
            changed=sum(r['change'][i]>1.e-6 for r in rows))
    v,b = result['learned'],result['untouched']
    passed = (v['legal']>=b['legal']+3 and v['stable']>=b['stable'] and min(v['halves'])>0 and
              all(v['legal']>result[k]['legal'] for k in ROLES[3:]))
    return dict(result=result,passed=passed)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK,
             prior.ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = job.Readout(files,limits)
    evidence = forecast(model)
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        old = prior.ROOT/f'case-{slot}.json.gz'
        files.update((path,old))
        d,previous = worker._read(path),worker._read(old)
        assert all(digest(k)==v for g in (d,previous) for k,v in g['pins'].items())
        cpu += d['cpu']
        for row,case,past in zip(d['rows'],cuts.cases(slot,files),previous['rows'],strict=True):
            assert row['slot']==slot and row['key']==past['key'] and row['id'] not in model.train
            for field in ('u','q','steps','awards'):
                np.testing.assert_array_equal(row[field][:2],[past[field][i] for i in (0,2)])
            z = check(row,case,train,limits,model)
            z['change'] = np.max(np.abs(np.array(row['u'])-row['u'][1]),axis=(1,2)).tolist()
            rows.append(z)
    result = measures(rows)
    assert len(rows)==93 and result['result']['untouched']['legal']==60
    print(evidence,result)
    worker._write(ROOT/'results.json',dict(rows=rows,evidence=evidence,**result,
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

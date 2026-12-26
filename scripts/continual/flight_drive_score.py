"""CL1396. Fixed public signals from each original history."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import flight_drive as fit
from .flight_drive import ROOT,MODEL,fork,model,data,timing

ORDER = ('local_readout','reuse','learned')
LEVELS = [35,40,45,50,55]


def probe(test,r,policy):
    assert r['seed'] not in policy['training']
    tape = np.array(r['commands'][0],float)
    np.testing.assert_array_equal(timing.play(r),tape)
    start = fit.prepare(r,tape)
    w = np.array([fit.INITIAL,policy['w']])
    u = np.concatenate([tape[None],fit.drive(w,r,tape,start)])
    k = start[0] if start else len(tape)
    assert (u[:,:k]==tape[:k]).all()
    p = np.array(r['params'])
    assert abs(u).max()<=34 and abs(u-p[110:115]).max()<=34
    assert abs(np.diff(u,axis=1)).max()<=8
    out = test(p,u)
    target = r['checks'][0]
    np.testing.assert_allclose(out[0,:len(target)],target,atol=1.e-7,rtol=0)
    v,z = out[:,1:,:2].transpose(2,0,1)
    counts = [np.cumprod((v>.05)&(z>=mm/1000),axis=1).sum(1).tolist() for mm in LEVELS]
    return dict(seed=r['seed'],level=r['level'],offer=r['offer'],start=start,runs=counts[2],levels=counts,
                costs=model.costs(u,(r,p)).tolist(),contacts=out[:,:5].tolist())


def statistics(rows):
    runs = np.array([r['runs'] for r in rows])
    original = runs[:,0]
    h = np.array([r['contacts'] for r in rows])
    return dict(hits=runs.sum(0).tolist(),pairs=(runs>=2).sum(0).tolist(),triples=(runs>=3).sum(0).tolist(),
                worse=(runs<original[:,None]).sum(0).tolist(),better=(runs>original[:,None]).sum(0).tolist(),
                lost_second=((runs==0)&(original[:,None]>0)).sum(0).tolist(),
                costs=np.mean([r['costs'] for r in rows],axis=0).tolist(),
                rises=(h[:,:,1:4,1].sum(0)*1000/32).tolist(),
                threshold=np.sum([r['levels'] for r in rows],axis=0).tolist())


def main():
    t = process_time()
    fit_data = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,fit_data['pins'])}
    raw = json.loads(data.DATA.read_text())['rows']
    sets = {}
    with fork.runtime() as test:
        for group in data.source.NAMES:
            for mode in data.source.BRANCHES:
                key = group+'_'+mode
                rows = [probe(test,r,fit_data) for r in raw if 'params' in r and r['history']==group and r['mode']==mode]
                s = statistics(rows)
                sets[key] = dict(rows=rows,stats=s)
                print(key,s)
    result = dict(order=ORDER,thresholds=LEVELS,sets=sets,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()

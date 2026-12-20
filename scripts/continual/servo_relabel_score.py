"""CL681. Reissue all commands and separate preserved wins from substitutions."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import servo_relabel as job,bridge_score as proof
from .servo_relabel import ROOT,ROLES,base
from .bridge_score import worker,digest,engine,cuts


def contrasts(rows):
    result = proof.stats(rows,ROLES)
    awards = np.array([r['awards'] for r in rows],bool)
    original = np.array([r['original'] for r in rows],bool)
    halves = np.array([r['game']<12 for r in rows])
    for i,k in enumerate(ROLES):
        v = result[k]
        d = awards[:,i,0].astype(int)-awards[:,1,0]
        z = awards[:,i].all(1).astype(int)-awards[:,1].all(1)
        x = awards[:,i,0].astype(int)-original[:,0]
        v.update(saved=int((d>0).sum()),displaced=int((d<0).sum()),stable_saved=int((z>0).sum()),
                 stable_lost=int((z<0).sum()),vs_nominal=[int((x>0).sum()),int((x<0).sum())],
                 halves=[int(d[select].sum()) for select in (halves,~halves)])
    b = result['frozen']
    def passes(v):
        return (v['legal']>=b['legal']+3 and v['stable']>=b['stable']+2 and min(v['halves'])>0
                and all(v['legal']>result[k]['legal'] for k in ('truncated','reverse')))
    return dict(result=result,passed={k:passes(result[k]) for k in ('inverse','both')})


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(proof.__file__),engine.motor.BANK}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = job.Bank(files,limits)
    rows,cpu = [],0.
    for slot in range(4):
        paths = [root/f'case-{slot}.json.gz' for root in (ROOT,base.ROOT)]
        files.update(paths)
        d,old = map(worker._read,paths)
        assert all(digest(k)==v for obj in (d,old) for k,v in obj['pins'].items())
        cpu += d['cpu']
        for r,case,nom in zip(d['rows'],cuts.cases(slot,files),old['rows'],strict=True):
            assert r['slot']==slot and r['id'] not in model.train and r['setting']['factor']==job.FACTOR
            assert r['key']==nom['key'] and r['id']==nom['id']
            engine.check(case[1],r['leg'],dict(side=nom['side'][0],hit=nom['hit'][0]))
            # Rolling tape on the changed arm has its own separately witnessed outcome.
            with patch.object(engine,'check',lambda *args:None):
                row = proof.check(r,case,train,limits,model)
            row['original'] = nom['awards'][2]
            rows.append(row)
    assert len(rows)==93 and sum(r['original'][0] for r in rows)==60
    result = contrasts(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-start,pins=proof.pins(files)))


if __name__=='__main__':
    report()

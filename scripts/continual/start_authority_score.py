"""CL685. Verify early cuts and measure extra physical opportunities."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import start_authority as trial,bridge_score as proof
from .start_authority import ROOT,ROLES,H,cuts,engine,job,bank,teacher
from .bridge_score import worker,digest,pins


def assess(rows):
    y = np.array([r['awards'] for r in rows],bool)
    stable = y.all(2)
    won = y[:,:,0]
    fault = ~won[:,1]
    ready = np.array([r['leg']==0 for r in rows])
    ids = np.array([r['id'] for r in rows])
    more = {}
    saved = []
    for k,span in [('early',slice(2,12)),('late',slice(12,22))]:
        rescued = fault&stable[:,span].any(1)
        saved.append(rescued)
        grouped = len(set(ids[rescued]))
        more[k] = dict(nominal=int((fault&won[:,span].any(1)).sum()),stable=int(rescued.sum()),
                       launches=grouped,opening=int((ready&rescued).sum()),
                       displacements=(won[:,1,None]&~won[:,span]).sum(0).tolist(),
                       stable_lost=(stable[:,1,None]&~stable[:,span]).sum(0).tolist(),
                       available=bool(grouped>=3 and rescued.sum()>=5))
    a,b = saved
    early,late = int((a&~b).sum()),int((b&~a).sum())
    return dict(stats=proof.stats(rows,ROLES),more=more,early=early,late=late,both=int((a&b).sum()),
                neither=int((fault&~a&~b).sum()),passed=early>=3 and early-late>=2)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(proof.__file__),engine.motor.BANK}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = trial.Model(files,limits)
    rows,excluded = [],[]
    cpu = 0.
    original = cuts.command
    def tape(train,p,t,r):
        return trial.first(p,t),original(train,p,t+H,r)
    for slot in range(4):
        paths = [root/f'case-{slot}.json.gz' for root in (ROOT,bank.ROOT)]
        files.update(paths)
        d,past = map(worker._read,paths)
        assert all(digest(k)==v for obj in (d,past) for k,v in obj['pins'].items())
        cpu += d['cpu']
        it = iter(d['rows'])
        for case,old in zip(cuts.cases(slot,files,H),past['rows'],strict=True):
            s,p,t,j,r,h = case
            assert (p['card']['id'],j)==(old['id'],old['leg'])
            if not teacher.eligible(p,t,s):
                excluded.append([old['id'],j])
                continue
            row = next(it)
            assert row['slot']==slot and row['id'] not in model.train and row['onset']==trial.first(p,t)
            assert not np.any(p['actions'][t:t+H])
            with patch.object(cuts,'command',tape),patch.object(job,'actors',trial.actors):
                record = proof.check(row,case,train,limits,model)
            for k,b in ((0,0),(1,5)):
                assert row['awards'][k][0]==old['awards'][b][0]
                assert row['steps'][k]==old['steps'][b]+H
                for key in ('u','q'):
                    np.testing.assert_allclose(row[key][k][H:],old[key][b],atol=1.e-10,rtol=0.)
            rows.append(record)
        assert next(it,None) is None
    assert len(rows)+len(excluded)==93
    result = assess(rows)
    print(len(rows),{k:v for k,v in result.items() if k!='stats'},result['stats']['unchanged'])
    worker._write(ROOT/'results.json',dict(rows=rows,excluded=excluded,**result,cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

"""CL668. Verify controls and test whether the new coordination is useful."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import release_transfer as job,bridge_score as audit,effect_modes,mode_feedback
from .release_transfer import ROOT,ROLES
from .bridge_score import check,engine,pins,worker,digest


def metrics(rows):
    ok = np.array([r['awards'] for r in rows])
    stable = ok.all(2)
    y = ok[:,:,0]
    failed = ~y[:,1]
    steep = np.array([r['key'][5]<-.75 for r in rows])
    panel = np.array([r['archive']==1 for r in rows])
    rescued = failed&stable[:,2:].any(1)
    wrist = int((failed&stable[:,[2,6]].any(1)).sum())
    counts = [int((mask&rescued).sum()) for mask in (~panel,panel)]
    hard = int((steep&rescued).sum())
    result = {}
    for i,k in enumerate(ROLES):
        result[k] = dict(legal=int(y[:,i].sum()),stable=int(stable[:,i].sum()),
            saved=int((y[:,i]&failed).sum()),lost=int((~y[:,i]&~failed).sum()),
            stable_saved=int((stable[:,i]&failed).sum()))
    return dict(n=len(rows),steep=int(steep.sum()),rescued=counts,wrist=wrist,hard=hard,
            legal_ceiling=int(y[:,1:].any(1).sum()),stable_ceiling=int(stable[:,1:].any(1).sum()),
            passed=min(counts)>0 and sum(counts)>=4 and hard>=2 and sum(counts)>wrist,result=result)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    bank = job.Readout(files,limits)
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        run = worker._read(path)
        assert all(digest(k)==v for k,v in run['pins'].items())
        cpu += run['cpu']
        previous = []
        for archive,base in enumerate((effect_modes,mode_feedback)):
            src = base.ROOT/f'case-{slot}.json.gz'
            files.add(src)
            d = worker._read(src)
            assert all(digest(k)==v for k,v in d['pins'].items())
            previous.extend((archive,r) for r in d['rows'] if r['leg'] and r['key'][1]<1 and r['key'][5]<0)
        for row,case,(idx,ref) in zip(run['rows'],job.cases(slot,files),previous,strict=True):
            assert row['slot']==slot and row['key']==ref['key']
            for k in ('u','q','steps','awards'):
                np.testing.assert_array_equal(row[k][:2],ref[k][:2])
            actors = bank.actors(np.asarray(row['key']))
            values = [np.stack([a.code,*(v for _,v in a.next)]) for a in actors]
            for code in values[1:]:
                np.testing.assert_array_equal(code[:,:,:2],values[0][:,:,:2])
            rows.append(dict(check(row,case,train,limits,bank),archive=idx))
    assert len(rows)==48
    result = metrics([r for r in rows if r['id']!=3452])
    donor = metrics([r for r in rows if r['id']==3452])
    print(result,donor)
    worker._write(ROOT/'results.json',dict(rows=rows,donor=donor,**result,
        cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

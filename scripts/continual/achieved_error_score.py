"""CL645. Audit memory writes and compare tracking with game outcomes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as audit, achieved_error as job
from .achieved_error import ROOT,ROLES,skill
from .bridge_score import check,stats,engine,pins,cuts,worker,digest


def summarize(rows):
    result = stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])[:,:,0]
    for k,role in enumerate(ROLES[1:]):
        log = [r['logs'][k] for r in rows]
        values = [x[2] for h in log for x in h['trace']]
        result[role].update(ticks=len(values),error=float(np.mean(values)),
                            gains=int((a[:,k+1]&~a[:,1]).sum()),lost=int((~a[:,k+1]&a[:,1]).sum()))
    f,c = result['frozen'],result['carry']
    passed = (c['legal']>=f['legal']+3 and c['stable']>=f['stable'] and c['legal']>=result['last']['legal']
              and c['legal']>max(result[k]['legal'] for k in ('reset','scrambled')))
    return result,passed


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK,
             skill.ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        old = skill.ROOT/f'case-{slot}.json.gz'
        files.update((path,old))
        d,previous = worker._read(path),worker._read(old)
        assert all(digest(k)==v for g in (d,previous) for k,v in g['pins'].items())
        model = job.Stream(files,limits)
        cpu += d['cpu']
        last = None
        for row,case,past in zip(d['rows'],cuts.cases(slot,files),previous['rows'],strict=True):
            assert row['slot']==slot and row['key']==past['key']
            if last is not None:
                assert (row['game'],row['leg'])>last
            last = row['game'],row['leg']
            for field in ('u','q','steps','awards'):
                np.testing.assert_array_equal(row[field][:2],[past[field][i] for i in (0,2)])
            model.start(row['leg'])
            r = check(row,case,train,limits,model)
            assert model.log()==row['logs']
            for k,(role,h) in enumerate(zip(ROLES[1:],r['logs'],strict=True)):
                initial = 0 if len(rows)==0 or rows[-1]['slot']!=slot or (
                    role=='reset' and not r['leg']) else rows[-1]['logs'][k]['end']
                assert initial==h['begin']
                assert h['end']==initial+(0 if role=='frozen' else len(h['trace']))
            rows.append(r)
    result,passed = summarize(rows)
    assert len(rows)==93 and result['frozen']['legal']==60
    print(result,passed)
    worker._write(ROOT/'results.json',dict(rows=rows,result=result,passed=passed,
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

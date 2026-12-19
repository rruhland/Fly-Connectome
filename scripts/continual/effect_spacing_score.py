"""CL639. Reissue with public feedback and separately identified teacher labels."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as prior, effect_spacing as job
from .effect_spacing import ROOT,ROLES,ORIGINAL,cuts,worker,digest
from .bridge_score import check,stats,engine,pins


def summarize(result):
    return dict(execution=result['teacher_single']['losses']>9,
                recovered=result['teacher_single']['losses']-result['teacher_short']['losses']>=10,
                improved=result['short']['legal']-result['single']['legal']>=10,
                live=result['short']['legal']>=60 and result['short']['stable']>=50)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(prior.__file__),engine.motor.BANK}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        model = job.Diagnosis(files,limits,slot)
        old = worker._read(ORIGINAL/f'case-{slot}.json.gz')
        cpu += d['cpu']
        for row,case,past in zip(d['rows'],cuts.cases(slot,files),old['rows'],strict=True):
            assert row['slot']==slot
            for field in ('u','q','steps','awards'):
                np.testing.assert_array_equal(row[field][:2],past[field][:2])
            rows.append(check(row,case,train,limits,model))
    result = stats(rows,ROLES)
    assert len(rows)==93 and result['rolling']['legal']==69
    decisions = summarize(result)
    print(result,decisions)
    worker._write(ROOT/'results.json',dict(rows=rows,result=result,decisions=decisions,
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

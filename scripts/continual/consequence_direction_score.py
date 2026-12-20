"""CL643. Check matched public labels, controller reissue and stable rescues."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as audit, consequence_direction as job
from .consequence_direction import ROOT,ROLES,history,prior
from .bridge_score import check,stats,engine,pins,cuts,worker,digest


def measures(rows):
    result = stats(rows,ROLES)
    awards = np.array([r['awards'] for r in rows])
    first = np.array([r['game']<12 for r in rows])
    base = awards[:,1,0]
    for i,k in enumerate(ROLES):
        saved = ~base & awards[:,i].all(1)
        result[k].update(stable_rescues=[int((saved&group).sum()) for group in (first,~first)],
            gains=int((~base&awards[:,i,0]).sum()),lost=int((base&~awards[:,i,0]).sum()))
    good = result['positive']
    n = good['stable_rescues']
    gate = sum(n)>=4 and min(n)>0 and all(good['stable']>result[k]['stable'] for k in ('negative','shuffle'))
    optical = all(good[k]>result['binary'][k] for k in ('stable','legal'))
    return dict(result=result,gate=gate,optical=optical)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK,
             prior.ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = job.Readout(files,limits)
    ids,alt,weights,score,reward = job.evidence(worker._read(history.ROOT/'results.json')['rows'])
    evidence = dict(n=len(ids),changed=int((reward!=0).sum()),aligned=int((score*reward>0).sum()),
                    held_loss=float(np.mean((score-reward)**2)),zero_loss=float(np.mean(reward**2)),
                    tied_fraction=float(abs(weights[0,reward==0]).sum()/.6))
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

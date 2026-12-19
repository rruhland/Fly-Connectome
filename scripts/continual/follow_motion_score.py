"""CL640. Verify command prefixes, the public online path and late losses."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import bridge_score as prior, follow_motion as job
from .follow_motion import ROOT,ROLES,practice
from .bridge_score import check,stats,engine,pins,cuts,worker,digest


def summarize(rows):
    result = stats(rows,ROLES)
    halves = [stats([r for r in rows if (r['game']>=12)==flag],ROLES) for flag in (False,True)]
    timing = result['short']['legal']>=53
    live = any(result[k]['legal']>=60 and result[k]['stable']>=50 for k in ('short','online'))
    local = all(all(h['online']['legal']>h[k]['legal'] for h in halves)
                and result['online']['stable']>=result[k]['stable'] for k in ('short','scrambled'))
    return dict(result=result,halves=halves,timing=timing,live=live,local=local)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(prior.__file__),engine.motor.BANK,
             practice.ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = job.Learned(files,limits)
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        old = practice.ROOT/f'case-{slot}.json.gz'
        files.update((path,old))
        d,previous = worker._read(path),worker._read(old)
        assert all(digest(k)==v for g in (d,previous) for k,v in g['pins'].items())
        cpu += d['cpu']
        for row,case,past in zip(d['rows'],cuts.cases(slot,files),previous['rows'],strict=True):
            s,p,t,j,r,h = case
            assert row['slot']==slot and row['key']==past['key']
            n = round(row['key'][2]*60)
            for k in (0,1,2):
                for field in ('u','q'):
                    np.testing.assert_array_equal(row[field][k][:n],past[field][k][:n])
            z = check(row,case,train,limits,model)
            z['old'] = np.asarray(past['awards'])[:,0].tolist()
            z['update_tick'] = next((i for i,(u,v) in enumerate(zip(row['u'][2],row['u'][3]))
                                      if u!=v and i<min(row['steps'][2:4])),None)
            if row['side'][0]:
                e = next(e for e in p['events'] if e['step']>=t and e.get('collider')=='learner_racket')
                assert e['kind']=='separation'
                z['late'] = float(e['time']*60-t-r['clock'])
            rows.append(z)
    assert len(rows)==93
    result = summarize(rows)
    assert result['result']['rolling']['legal']==69
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cycles=sum(sum(r['steps']) for r in rows),
                   cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

"""CL595. Compare an equal-budget teacher, including all failed searches."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import miss_vector as job,contact_retest as old,edge_teacher_score as verify
from .miss_vector import ROOT,cuts,worker,teacher,digest,engine


def closest(data):
    summary = []
    for r in data['rounds']:
        cost = np.asarray(r['cost'])[:,0]
        missed = ~np.asarray(r['hit'])[:,0]
        gap = None if not missed.any() else float((min(cost[missed])-20.)*200.)
        summary.append(dict(hit=int((~missed).sum()),closest_miss_mm=gap))
    return summary


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(old.__file__),Path(verify.__file__),old.ROOT/'results.json'}
    train = worker.training(files)
    rows = []
    cpu = 0.
    for i in (0,2,3):
        batches = []
        for folder in (old.ROOT,ROOT):
            path = folder/f'case-{i}.json.gz'
            files.add(path)
            d = worker._read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            batches.append({r['id']:r for r in d['rows']})
        cpu += d['cpu']
        for s,p,t,j,r,h in cuts.cases(i,files):
            uid = p['card']['id']
            if uid not in job.TARGETS or j!=p['offers']-1:
                continue
            a,b = [z.pop(uid) for z in batches]
            assert a['clock']==b['clock']==r['clock'] and a['leg']==b['leg']==j
            u = cuts.command(train,p,t,r)
            for k in ('x','hit','legal','cost'):
                assert a['nominal']['rounds'][0][k]==b['nominal']['rounds'][0][k]
            engine.check(p,j,dict(hit=b['nominal']['rounds'][0]['hit'][0][0],side=0))
            before = verify.trace(a,'nominal',u)
            with patch.object(teacher,'propose',job.propose):
                after = verify.trace(b,'nominal',u)
            rows.append(dict(id=uid,leg=j,old=before,new=after,prior=closest(a['nominal']),trace=closest(b['nominal'])))
            print(uid,after,rows[-1]['trace'],flush=True)
        assert not batches[1]
    assert tuple(r['id'] for r in rows)==job.TARGETS
    confirmed = {k:[r['id'] for r in rows if r[k]['verified']] for k in ('old','new')}
    passed = set(confirmed['old'])<set(confirmed['new'])
    cpu += process_time()-start
    print(confirmed,passed,cpu)
    worker._write(ROOT/'results.json',dict(rows=rows,confirmed=confirmed,passed=passed,cpu=cpu,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

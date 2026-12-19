"""CL597. Reissue all controls and check paired effects on both native rosters."""
from pathlib import Path
import sys
import numpy as np
from . import conditioned_reach as job, return_memory_score as compare
from .conditioned_reach import ROOT, ROLES, worker, roster, digest, engine


def totals(rows):
    return {k:np.sum([r[k] for r in rows],axis=0).tolist()
            for k in ('hit','legal','stable','directed')}


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__),Path(compare.__file__),roster.ROOT/'results.json'}
    bank = job.Bank(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for case,row in zip(roster.cases(slot,files),d['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            np.testing.assert_array_equal(row['u'],bank.issue(p,t,r))
            out = row['outcomes']
            engine.check(p,j,out[0])
            key = r['choice']['key']
            rows.append(dict(id=row['id'],panel=slot//2,game=int(s['index'][0]),leg=j,key=key,
                             legal=[bool(v['side']) for v in out],stable=[v['stable'] for v in out],
                             hit=[v['hit'] for v in out],directed=[bool(key and v['side']==key) for v in out]))
    panels = []
    passed = True
    for i,(n,paid) in enumerate(((122,98),(66,42))):
        group = [r for r in rows if r['panel']==i]
        count = totals(group)
        assert len(group)==n and count['legal'][0]==paid
        diff = {k:compare.compare(group,1,j) for j,k in enumerate(ROLES) if j!=1}
        lost = [r['id'] for r in group if not r['leg'] and r['legal'][0] and not r['legal'][1]]
        passed &= diff['rolling']['delta']>0 and diff['rolling']['stable']>=0 and not lost
        early = [r for r in group if r['leg'] in (1,2)]
        panels.append(dict(totals=count,early=compare.compare(early,1,0),
                           diff=diff,lost_openings=lost))
    agg = totals(rows)
    missed = totals([r for r in rows if not r['hit'][0]])
    passed &= (agg['legal'][1]>max(agg['legal'][2:]) and missed['hit'][1]>=3 and missed['legal'][1]>=2)
    result = dict(roles=ROLES,practice=len(bank.keys),panels=panels,totals=agg,misses=missed,cpu=cpu,passed=passed)
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

"""CL616. Audit transfer of paired motor repairs across the two public rosters."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import numpy as np
from . import repair_map as job,return_memory_score as compare
from .repair_map import ROOT,ROLES,worker,engine,digest,roster


def report():
    start = process_time()
    files = {Path(__file__),Path(compare.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    bank = job.Bank(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        for (s,p,t,j,r,_),saved in zip(roster.cases(slot,files),d['rows'],strict=True):
            before = perf_counter_ns()
            issued,weight = bank.issue(p,t,r)
            elapsed = perf_counter_ns()-before
            np.testing.assert_array_equal(saved['u'],issued)
            assert np.all(issued[:,:job.K]==issued[0,:job.K]) and np.abs(issued).max()<=.8
            assert (p['card']['id'],j)==(saved['id'],saved['leg'])
            out = saved['outcomes']
            engine.check(p,j,out[0])
            rows.append(dict(launch=saved['id'],leg=j,game=int(s['index'][0]),panel=slot//2,
                             weight=weight,elapsed_ns=elapsed,
                             changed=np.any(issued!=issued[0],axis=(1,2)).tolist(),
                             hit=[v['hit'] for v in out],legal=[bool(v['side']) for v in out],
                             stable=[v['stable'] for v in out]))
    reports = []
    passed = True
    for i,n,paid in [(0,122,98),(1,66,42)]:
        group = [r for r in rows if r['panel']==i]
        counts = {k:np.sum([r[k] for r in group],axis=0).tolist() for k in ('changed','hit','legal','stable')}
        assert len(group)==n and counts['legal'][0]==paid
        diff = compare.compare(group,1,0)
        lost = [r['launch'] for r in group if r['leg']==0 and r['legal'][0] and not r['legal'][1]]
        passed &= diff['delta']>0 and diff['stable']>=0 and not lost
        reports.append(dict(counts=counts,difference=diff,lost_openings=lost))
    total = np.sum([r['counts']['legal'] for r in reports],axis=0)
    largest = max(r['difference']['delta']-r['difference']['without_best'] for r in reports)
    passed &= bool(total[1]-total[0]>largest and total[1]>max(total[2:]))
    ms = (np.percentile([r['elapsed_ns'] for r in rows],[50,99])/1.e6).tolist()
    print(reports,total,passed,ms)
    worker._write(ROOT/'results.json',dict(reports=reports,roles=ROLES,passed=passed,rows=rows,
                  cpu=cpu+process_time()-start,verify_ms=ms,pins={
                  str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()

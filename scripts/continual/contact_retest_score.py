"""CL566. Audit the nominal teacher on every remaining failure."""
from pathlib import Path
from time import process_time
import sys
from . import contact_retest as job, edge_teacher_score as verify
from .contact_retest import ROOT,teacher,cuts,worker,digest,engine


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    old = teacher.lab.ROOT/'results.json'
    files = {Path(__file__),Path(teacher.__file__),Path(job.__file__),Path(verify.__file__),old}
    train = worker.training(files)
    previous = {r['id']:r for r in worker._read(old)['rows'] if r['id'] not in teacher.TARGETS}
    rows = []
    cpu = 0.
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        by = {r['id']:r for r in d['rows']}
        for s,p,t,j,r,h in cuts.cases(i,files):
            uid = p['card']['id']
            if uid in teacher.TARGETS or j!=p['offers']-1:
                continue
            row = by.pop(uid)
            assert row['clock']==r['clock'] and row['leg']==j
            prior = previous.pop(uid)
            before = row['nominal']['rounds'][0]['hit'][0][0]
            engine.check(p,j,dict(hit=before,side=0))
            changes = verify.trace(row,'nominal',cuts.command(train,p,t,r))
            rows.append(dict(id=uid,game=int(s['index'][0]),leg=j,contact=before,
                         old=bool(prior['common']),**changes))
        assert not by
    assert not previous and len(rows)==20 and sum(r['old'] for r in rows)==7
    def totals(group):
        return dict(n=len(group),nominal=sum(r['legal'][0]>0 for r in group),
            old=sum(r['old'] for r in group),stable=sum(bool(r['stable']) for r in group),
            added=sum(bool(r['stable']) and not r['old'] for r in group),
            lost=sum(not r['stable'] and r['old'] for r in group),
            repeat=sum(r['verified'] for r in group))
    total = totals(rows)
    misses = totals([r for r in rows if not r['contact']])
    passed = total['added']-total['lost']>=3 and total['repeat']>=9 and misses['repeat']>=1
    cpu += process_time()-start
    print(total,misses,passed,cpu)
    worker._write(ROOT/'results.json',dict(rows=rows,total=total,misses=misses,passed=passed,cpu=cpu,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

"""CL512. Rebuild chronological lesson and verify matched public commands."""
from pathlib import Path
import sys
import numpy as np
from . import flex_transfer_lesson as job
from .flex_transfer_lesson import ROOT,ROLES,worker,teacher,cuts,digest


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__)}
    train = worker.training(files)
    lesson = job.learn(train,files)
    changed = []
    branches = count = legal = stable = 0
    cpu = 0.
    for slot in range(4):
        src = ROOT/f'case-{slot}.json.gz'
        files.add(src)
        data = worker._read(src)
        assert all(digest(f)==v for f,v in data['pins'].items())
        cpu += data['cpu']
        for (s,p,t,j,r,_),row in zip(cuts.cases(slot,files),data['rows'],strict=True):
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            teacher.engine.check(p,j,row['outcomes'][0])
            u = cuts.command(train,p,t,r)
            expect = u[None]
            if job.use(int(s['index'][0]),train,r):
                assert r['revision']['length']>4 and not r['revision']['changed']
                expect = job.apply(lesson,u,r['clock'])
                assert len(expect)==10 and (expect[1:]!=u).any(axis=(1,2)).all()
                changed.append(dict(id=row['id'],leg=j,outcomes=row['outcomes']))
            np.testing.assert_array_equal(expect,row['u'])
            count += 1
            legal += bool(row['outcomes'][0]['side'])
            stable += row['outcomes'][0]['stable']
            branches += row['branches']
    assert (count,legal,stable)==(93,69,64)
    assert {r['id'] for r in changed}=={14177,8395,4761}
    results = {}
    for i,k in enumerate((*ROLES,*[f'alternative{j}' for j in range(1,7)])):
        pairs = [(r['outcomes'][0],r['outcomes'][i]) for r in changed]
        results[k] = dict(legal=legal+sum(int(bool(b['side']))-int(bool(a['side'])) for a,b in pairs),
            stable=stable+sum(int(b['stable'])-int(a['stable']) for a,b in pairs),
            saves=sum(not a['side'] and b['stable'] for a,b in pairs),
            losses=sum(bool(a['side']) and not b['side'] for a,b in pairs))
    d = results['change']
    keep = d['saves']>=2 and not d['losses'] and all(d['saves']>results[x]['saves'] for x in ('whole','reverse'))
    maximum = sum(any(r['outcomes'][i]['stable'] for i in (1,4,5,6,7,8,9)) for r in changed)
    print(results,keep,maximum,branches,cpu)
    out = dict(changed=changed,scores=results,held=count,keep=keep,ceiling=maximum,branches=branches,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',out)


if __name__=='__main__':
    report()

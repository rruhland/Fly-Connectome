"""CL571. Reconstruct the public height change and count saves and losses."""
from pathlib import Path
import sys
import numpy as np
from . import height_slope as job, phase_cost as reference, return_memory_score as compare
from .height_slope import cuts,digest,worker,ROOT,ROLES,engine


def report():
    sys.setrecursionlimit(6000)
    path = reference.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),path,Path(compare.__file__)}
    train = worker.training(files)
    labels = {(r['id'],r['leg']):r['z'][0][0] for r in worker._read(path)['rows']}
    rows = []
    cpu = 0.
    for slot in range(4):
        f = ROOT/f'case-{slot}.json.gz'
        files.add(f)
        data = worker._read(f)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        for case,row in zip(cuts.cases(slot,files),data['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            actual = labels.pop((row['id'],j))
            out = row['outcomes']
            engine.check(p,j,out[0])
            u,info = job.propose(train,p,t,r)
            np.testing.assert_array_equal(row['u'],u)
            item = dict(id=row['id'],leg=j,game=int(s['index'][0]),legal=[bool(v['side']) for v in out],
                        stable=[v['stable'] for v in out],hit=[v['hit'] for v in out],height=actual)
            if info:
                k = info['trigger']
                for z,delta in enumerate((0,1,1,0,1,7)):
                    np.testing.assert_array_equal(u[z,:k+delta],u[0,:k+delta])
                item.update(info,cue=r['choice']['f'][1])
                if actual is not None:
                    item['errors'] = [1000*abs(item[name]-actual) for name in ('cue','planned','early','late')]
            rows.append(item)
    assert len(rows)==93 and not labels
    y = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('legal','stable','hit')}
    assert y['legal'][0]==69 and y['stable'][0]==64
    differences = {k:compare.compare(rows,1,i) for i,k in enumerate(ROLES) if i!=1}
    errors = np.array([r['errors'] for r in rows if 'errors' in r])
    base = differences['rolling']
    passed = (min(base['delta'],differences['reverse']['delta'])>=3 and min(base['halves'])>0
              and base['openings']>=0 and base['stable']>=2
              and min(differences[k]['delta'] for k in ('early','late'))>0)
    result = dict(cpu=cpu,totals=y,roles=ROLES,differences=differences,passed=passed,n=len(errors),
                  error_mm=np.percentile(errors,[50,90,100],axis=0).tolist())
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

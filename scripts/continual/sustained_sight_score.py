"""CL498. Reconstruct all commands before scoring the fixed-offer outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import sustained_sight as job
from .sustained_sight import worker,ROOT,ROLES


def summary(rows):
    original = [r['outcomes'][0] for r in rows]
    results = {}
    for i,k in enumerate(ROLES):
        current = [r['outcomes'][i] for r in rows]
        def ids(condition):
            return [[r['id'], r['leg']] for r,a,b in zip(rows,original,current,strict=True) if condition(a,b)]
        results[k] = dict(legal=sum(bool(o['side']) for o in current),stable=sum(o['stable'] for o in current),
                          saves=ids(lambda a,b:not a['side'] and b['side']),
                          robust_saves=ids(lambda a,b:not a['side'] and b['stable']),
                          lost=ids(lambda a,b:a['side'] and not b['side']))
    return results


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__)}
    train = worker.training(files)
    panels = []
    cpu = branches = 0
    for k in range(2):
        log = job.updates(k,files)
        rows = []
        for slot in (2*k,2*k+1):
            src = ROOT/f'case-{slot}.json.gz'
            files.add(src)
            data = worker._read(src)
            assert all(worker.digest(f)==v for f,v in data['pins'].items())
            cpu += data['cpu']
            for (_,p,t,j,r,_),row in zip(worker.replay.cases(slot,files),data['rows'],strict=True):
                assert (row['id'],row['leg'])==(p['card']['id'],j)
                worker.native.check(p,j,row['outcomes'][0])
                original = worker.replay.command(train,p,t,r)
                u = job.options(train,original,p,t,r,log)
                assert (u[:,:4]==original[:4]).all()
                np.testing.assert_array_equal(u,row['u'])
                branches += row['branches']
                if (row['id'],t) in log:
                    rows.append(row)
                else:
                    assert (u==original).all()
        assert len(rows)==len(log)
        stats = summary(rows)
        panels.append(dict(n=len(rows),stats=stats))
        print(len(rows),[(k,v['legal'],v['stable'],len(v['saves']),len(v['lost'])) for k,v in stats.items()])
    def passes(k):
        ids = {uid for p in panels for uid,j in p['stats'][k]['robust_saves']}
        return len(ids)>=2 and all(p['stats'][k][m]>p['stats']['original'][m]
                                  for m in ('legal','stable') for p in panels)
    retained = [k for k in ROLES[1:] if passes(k)]
    advantage = passes('online') and all(sum(p['stats']['online'][m]-p['stats'][k][m] for p in panels)>0
                            for m in ('legal','stable') for k in ('raw','cold','frozen','half'))
    result = dict(panels=panels,retained=retained,online=advantage,cpu=cpu,branches=branches,
                  pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    print(retained,advantage,branches,cpu)


if __name__=='__main__':
    report()

"""Check CL482 command reconstruction and counterfactual coverage."""
from pathlib import Path
import sys
import numpy as np
from . import reachable_recall as job
from .reachable_recall import worker, ROOT


def scores(rows):
    def group(k):
        old = [r['outcomes'][0] for r in rows]
        new = [r['outcomes'][k] for r in rows]
        def ids(predicate):
            return [[r['id'], r['leg']] for r,a,b in zip(rows,old,new,strict=True) if predicate(a,b)]
        return dict(legal=sum(bool(v['side']) for v in new), stable=sum(v['stable'] for v in new),
                    saves=ids(lambda a,b: not a['side'] and b['side']),
                    lost=ids(lambda a,b: a['side'] and not b['side']))
    return {name:group(k) for k,name in enumerate(job.ROLES)}


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__), Path(job.__file__)}
    train = worker.training(files)
    limits = worker.native.motor.Motor(False).limits
    panels = [[], []]
    cpu = branches = 0
    for slot in range(4):
        files.add(ROOT/f'case-{slot}.json.gz')
        data = worker._read(ROOT/f'case-{slot}.json.gz')
        assert all(worker.digest(k)==v for k, v in data['pins'].items())
        cpu += data['cpu']
        for (_, p, t, j, req, _), row in zip(worker.replay.cases(slot, files), data['rows'], strict=True):
            assert (row['id'], row['leg']) == (p['card']['id'], j)
            worker.native.check(p, j, row['outcomes'][0])
            u = worker.replay.command(train, p, t, req)
            f = req['choice']['f']
            variants = job.options(train, u, np.asarray(p['obs'][t][3][:5]), limits, req['choice'])
            np.testing.assert_array_equal(variants, row['u'])
            assert len(variants)==len(row['outcomes']) and np.abs(variants).max()<=.8
            branches += row['branches']
            panels[slot//2].append(dict(row, low=f[1]<1 and f[5]<0))
    assert list(map(len, panels))==[77,84]
    groups = [dict(all=scores(p), low=scores([r for r in p if r['low']]),
                   ordinary=scores([r for r in p if not r['low']])) for p in panels]
    for g in groups:
        for key,v in g.items():
            print(key, [(r,d['legal'],d['stable'],len(d['saves']),len(d['lost'])) for r,d in v.items()])
    def passes(k,b):
        return all(all(g['all'][k][m]>g['all']['original'][m] for g in groups)
                   and sum(g['all'][k][m]-g['all'][b][m] for g in groups)>0 for m in ('legal','stable'))
    kept = [k for k,b in (('reachable','original'), ('reachable_feedback','feedback')) if passes(k,b)]
    print(kept,cpu,branches)
    worker._write(ROOT/'results.json', dict(stats=groups, passed=kept, cpu=cpu, branches=branches,
        pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files}))


if __name__=='__main__':
    report()

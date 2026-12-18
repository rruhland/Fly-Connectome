"""CL480. Verify prefix and movements, measure exits and tape robustness."""
from pathlib import Path
import sys
import numpy as np
from . import release_stops as job
from .release_stops import worker, ROOT


def stats(rows, k):
    outcomes = [row['outcomes'][k] for row in rows]
    def med(key):
        values = [o[key] for o in outcomes if o['hit']]
        return float(np.median(values)) if values else None
    return dict(contact=sum(v['hit'] for v in outcomes), legal=sum(bool(v['side']) for v in outcomes),
                stable=sum(v['stable'] for v in outcomes), forward=med('forward'), vertical=med('vertical'),
                saved=[[row['id'], row['leg']] for row, v in zip(rows, outcomes) if v['stable']])


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__), Path(job.__file__)}
    train = worker.training(files)
    stride = worker.native.motor.Motor(False).limits[0, :5]
    panels, timings = [[], []], []
    cpu = branches = total = 0
    for slot in range(4):
        files.add(ROOT/f'case-{slot}.json.gz')
        data = worker._read(ROOT/f'case-{slot}.json.gz')
        assert all(worker.digest(k)==v for k, v in data['pins'].items())
        cpu += data['cpu']
        for (_, p, t, j, req, _), row in zip(worker.replay.cases(slot, files), data['rows'], strict=True):
            assert (row['id'], row['leg']) == (p['card']['id'], j)
            worker.native.check(p, j, row['outcomes'][0])
            u = worker.replay.command(train, p, t, req)
            f, x = req['choice']['f'], p['obs'][t+job.READ][1]
            variants = job.options(u, stride, f, x)
            np.testing.assert_array_equal(variants, row['u'])
            assert len(variants) == len(row['outcomes'])
            assert (variants[:, :job.READ]==u[:job.READ]).all()
            total += 1
            branches += row['branches']
            if job.eligible(f):
                assert not row['outcomes'][0]['side']
                panels[slot//2].append(row)
                timings.append(dict(slot=slot, launch=row['id'], leg=j, updated=job.update(x),
                                   cue=req['clock'], actual=row['outcomes'][0].get('tick'),
                                   changed=(variants!=u).any((1, 2)).tolist()))
    assert total == 161
    groups = [{r:stats(p, k) for k,r in enumerate(job.ROLES)} for p in panels]
    for g in groups:
        print([(k, v['contact'], v['legal'], v['stable'], v['saved']) for k,v in g.items()])
    def passes(k):
        ids = {v[0] for g in groups for v in g[k]['saved']}
        return (len(ids)>=2 and sum(g[k]['legal']-g['old']['legal'] for g in groups)>0 and
                all(g[k]['stable']>=2 and g[k]['stable']>max(g[u]['stable'] for u in ('turn','drive'))
                    for g in groups))
    common = [k for k in ('both','half','earlier') if passes(k)]
    print(common, cpu, branches)
    worker._write(ROOT/'results.json', dict(stats=groups, timings=timings, passed=common, cpu=cpu,
        branches=branches, pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files}))


if __name__=='__main__':
    report()

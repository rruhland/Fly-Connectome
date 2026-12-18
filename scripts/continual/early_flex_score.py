"""Reconstruct affected offers and all direct-joint interventions."""
from pathlib import Path
import sys
import numpy as np
from . import early_flex as job
from .early_flex import worker, ROOT


def score(rows):
    out = np.array([[bool(v['side']), v['stable'], v['hit']] for a in rows
                    for v in a['outcomes']]).reshape(len(rows), len(job.CHANGES), 3)
    legal, stable, hit = out.transpose(2, 0, 1)
    def ids(test):
        return [[r['id'], r['leg']] for r, ok in zip(rows, test, strict=True) if ok]
    def count(ok, safe, contact):
        return dict(legal=int(sum(ok)), stable=int(sum(safe)), hit=int(sum(contact)),
                    rescues=ids(~legal[:, 0] & safe), lost=ids(legal[:, 0] & ~ok),
                    saves=ids(~legal[:, 0] & ok))
    return dict(n=len(rows), any=count(*(v.any(1) for v in (legal, stable, hit))),
                by_action=[count(*a) for a in zip(legal.T, stable.T, hit.T)])


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__), Path(job.__file__)}
    train = worker.training(files)
    stride = worker.native.motor.Motor(False).limits[0, :5]
    panels = [[], []]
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
            f = req['choice']['f']
            variants = job.options(u, stride, f)
            np.testing.assert_array_equal(variants, row['u'])
            assert len(variants) == len(row['outcomes'])
            total += 1
            branches += row['branches']
            if job.low(f):
                assert np.all((variants[1:] != u).any((1, 2)))
                panels[slot//2].append(row)
    assert total == 161
    groups = []
    for rows in panels:
        assert len(rows) == 15
        groups.append(dict(all=score(rows), short=score([r for r in rows if r['clock']<24]),
                           long=score([r for r in rows if r['clock']>=24])))
        for name, g in groups[-1].items():
            print(name, g['n'], [(v['legal'], v['stable']) for v in g['by_action']], g['any'])
    def gains(v, orig):
        return v['stable'] > orig['stable'] and len(v['lost'])<=1
    common = [k for k in range(1, len(job.CHANGES)) if all(
        gains(g['all']['by_action'][k], g['all']['by_action'][0]) for g in groups)]
    passed = bool(common) and all(len(g['all']['any']['rescues'])>=3 for g in groups)
    print(common, passed, cpu, branches)
    worker._write(ROOT/'results.json', dict(stats=groups, changes=job.CHANGES, common=common,
        passed=passed, cpu=cpu, branches=branches,
        pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files}))


if __name__ == '__main__':
    report()

"""CL885. Separate height sensitivity from changes to the step size."""
from pathlib import Path
from time import process_time

import numpy as np

from . import contact_resolution as job
from . import motion_reuse_score as grid_score
from .contact_resolution import audit, ROOT, grid


def sensitivity(v, a):
    # Rows are launches, then heights, then step factors.
    assert v.shape == a.shape+(3,)
    hit = np.isfinite(v).all(-1)
    assert hit[:, 0].all() and hit[a].all()
    paired = hit.all(-1)
    norm = lambda x: np.linalg.norm(x, axis=-1)
    spread = norm(v[:, 1:]-v[:, :1])[paired[:, 1:]]
    discrepancy = norm(np.diff(v, axis=2))[paired]
    variation = np.median(spread, axis=0)
    shift = np.median(discrepancy, axis=0)
    return dict(legal=a[:, 0].sum(0).tolist(), stable=a.all(1).sum(0).tolist(),
                overall=a.sum((0, 1)).tolist(), contact=hit.sum((0, 1)).tolist(), paired=int(paired.sum()),
                mean=v[paired].mean(0).tolist(), variation=variation.tolist(), discrepancy=shift.tolist(),
                smaller=int((spread[:, -1] < spread[:, 0]).sum()),
                flips=(a[:, :, 1:] != a[:, :, :-1]).sum((0, 1)).tolist(),
                confound=bool(variation[-1] < .5*variation[0] and shift[-1] < shift[0]))


def report():
    start = process_time()
    files = {Path(__file__), Path(grid_score.__file__), Path(job.__file__), Path(audit.__file__), Path(grid.__file__)}
    rows, cpu = [], 0.
    for slot in range(4):
        run = audit.load(ROOT/f'case-{slot}.json.gz', files)
        old = audit.load(grid.ROOT/f'case-{slot}.json.gz', files)
        cpu += run['cpu']
        for r, s in zip(run['rows'], old['rows'], strict=True):
            assert r['id'] == s['id'] and r['game'] == s['game']
            for mode in job.source.LEVELS:
                for h, g in zip(r[mode], s[mode], strict=True):
                    for name in ('legal', 'exit', 'tick'):
                        assert h[name][::4] == [g[name][0], g[name][1+r['game']]]
            rows.append(r)
    rows.sort(key=lambda r:r['game'])
    assert [r['game'] for r in rows] == list(range(24))
    result = {}
    for mode in job.source.LEVELS:
        a, t, v = grid_score.arrays(rows, mode)
        assert a.shape == (24, 8, 5) and np.array_equal(np.isfinite(t), np.isfinite(v).all(-1))
        for i, role in enumerate(('original', 'selected')):
            block = slice(i*4, (i+1)*4)
            result[mode+'_'+role] = sensitivity(v[:, block].swapaxes(1, 2), a[:, block].swapaxes(1, 2))
    print(result)
    result.update(cpu=cpu+process_time()-start, pins={str(f.resolve().relative_to(Path.cwd())):
                  audit.digest(f) for f in files})
    job.teacher.job.worker._write(ROOT/'results.json', result)


if __name__ == '__main__':
    report()

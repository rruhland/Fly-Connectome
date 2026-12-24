"""CL920. Is there enough complementarity to learn a recall decision?"""
from pathlib import Path
from time import process_time
import numpy as np

from . import movement_recall as job
from .movement_recall import ROOT, ROLES, worker, load, digest


def compare(rows):
    wins = np.array([r['wins'] for r in rows])
    hit = np.array([r['contacts'][0] for r in rows])
    variation = np.array([r['variation'] for r in rows])
    assert wins.shape == (len(rows), 3, len(ROLES))
    assert not (wins[:, 0] & ~hit).any()
    y, z = wins[:, 0], wins.all(1)
    failed = ~y[:, 0]
    saved = int((failed & y.any(1)).sum())
    robust = int((failed & z.any(1)).sum())
    return dict(n=len(rows), legal=y.sum(0).tolist(), stable=z.sum(0).tolist(), contact=hit.sum(0).tolist(),
                variation=variation.mean(0).tolist(), saves=(failed[:, None] & y).sum(0).tolist(),
                losses=(~failed[:, None] & ~y).sum(0).tolist(),
                best_any=saved, best_stable=robust, advance=saved >= 4 and robust*2 >= saved)


def main():
    files = {Path(__file__), Path(job.__file__)}
    start = process_time()
    data = [load(ROOT/f'case-{slot}.json.gz', files) for slot in range(4)]
    rows = [r for d in data for r in d['rows']]
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 66
    panels = {k: compare([r for r in rows if r['game']//24 == p]) for p, k in enumerate(('909', '914'))}
    print(panels, compare(rows))
    worker._write(ROOT/'results.json', dict(panels=panels, combined=compare(rows), roles=list(ROLES),
        advance=all(p['advance'] for p in panels.values()), cpu=sum(d['cpu'] for d in data)+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

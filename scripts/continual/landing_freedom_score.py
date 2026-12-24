"""CL919. Charge displacement of previous wins to both teachers."""
from pathlib import Path
from time import process_time
import numpy as np

from . import landing_freedom as trial
from .landing_freedom import ROOT, states, worker, load, digest


def count(rows):
    y = np.array([[r['carry'], r['centered'], r['wins']] for r in rows])
    def one(w):
        return dict(legal=w.sum(0).tolist(), saved=(w[:, 2:3] & ~w[:, :2]).sum(0).tolist(),
                    lost=(~w[:, 2:3] & w[:, :2]).sum(0).tolist())
    return dict(n=len(rows), contact=np.sum([r['hits'] for r in rows], axis=0).tolist(),
                nominal=one(y[:, :, 0]), stable=one(y.all(2)),
                radius=[float(np.median([r[k] for r in rows])) for k in ('offset', 'center', 'radius')],
                openings=sum(r['leg'] == 0 for r in rows))


def main():
    start = process_time()
    files = {Path(__file__), Path(trial.__file__)}
    cpu = 0.
    records = []
    for slot in range(4):
        data = load(ROOT/f'case-{slot}.json.gz', files)
        cpu += data['cpu']
        old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
        for r, b in zip(data['rows'], old, strict=True):
            assert all(r[k] == b[k] for k in ('game', 'leg', 'id'))
            assert ('wins' in r) == (r['offset'] > .055 and b['length'] > 4)
            if 'wins' in r:
                records.append(dict(r, carry=[w[0] for w in b['wins']], centered=[w[3] for w in b['wins']],
                               hits=[b['contact'][0], b['contact'][3], r['contacts'][0]]))
    panels = {k: count([r for r in records if r['game']//24 == p]) for p, k in enumerate(('909', '914'))}
    combined = count(records)
    s = combined['stable']['legal']
    passed = (s[2] >= max(s[:2]) and all(v['nominal']['legal'][2] > max(v['nominal']['legal'][:2])
                                          for v in panels.values()))
    print(panels, combined, passed)
    worker._write(ROOT/'results.json', dict(panels=panels, combined=combined, passed=passed,
        cpu=cpu+process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

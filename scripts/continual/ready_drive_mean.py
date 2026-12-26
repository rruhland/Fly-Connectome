"""CL1610. Replace all test-time actuator inference by one practice mean."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import ready_drive_play as active
from .ready_drive_play import ROOT, prep, fit, law, fork, src, ref


def main():
    files = [ROOT/'MEAN.md', Path(__file__), ROOT/'fit.json']
    model = json.loads((ROOT/'fit.json').read_bytes())
    prior = active.brake.response.Profile().model.w
    mean = np.mean([r['body'] for r in model['records']], axis=0)
    assert len(model['records']) == 112
    w = np.array(model['model']['w'])
    archives = []
    for name in ('results', 'return'):
        path = ROOT/f'{name}.json.gz'
        data = json.loads(gzip.decompress(path.read_bytes()))
        paths = [Path(k) for k in data['pins']]
        assert src.pins(paths) == data['pins']
        files += [path, *paths]
        archives.append(data)
    primary, own = archives
    nominal = [r for r in primary['rows'] if tuple(r['layout']) in prep.mem.ARMS]
    trials = nominal+primary['stresses']
    rows = []
    for r in trials:
        r['layout'] = tuple(r['layout'])
    lookup = {(r['panel'], r['seed'], r['layout'], r['stress']):r for r in trials}
    original = active.Player('fixed', prior)
    with law.runtime(fork) as sim:
        for panel, history in prep.mem.dataset(files):
            for order in prep.mem.ARMS:
                for sign in (None, *fit.SIGNS):
                    for e, z in history:
                        row = lookup[panel, z['seed'], order, sign]
                        p = active.exchange(e['r']['params']) if row['arm'] else np.array(e['r']['params'])
                        p[106] = row['sign']
                        inputs = (mean, original.table)
                        tapes = np.stack([fit.issue(active.job.design(e, z, v), w[None], False)[0]
                                          for v in inputs])
                        y = sim(p, tapes, law.calibration(panel, p[109], 2., 0.))
                        n = fit.prev.count(y, e['deadline'])
                        table = row['table']['fixed']
                        assert tapes[1, :, 1:4].tolist() == table['commands']
                        assert y[1, y[1, :, 3]>0, :5].tolist() == table['contacts']
                        assert int(n[1]) == table['hits']
                        result = active.record(y[0], n[0], p, tapes[0], e, None)
                        row['table']['mean'] = result
                        rows.append(dict(panel=panel, seed=z['seed'], layout=order, stress=sign, result=result))
    assert len(rows) == len(trials) == 384
    stats = active.summarize(nominal, 'mean', primary['stresses'])
    paired = {}
    for key, batch, name in [('frozen', nominal, 'fixed'), ('ready', nominal, 'ready'),
                             ('own', own['rows'], 'ready')]:
        for a, b in zip(nominal, batch, strict=True):
            assert (a['panel'], a['seed'], a['layout']) == (b['panel'], b['seed'], tuple(b['layout']))
        gap = np.array([a['table']['mean']['hits']-b['table'][name]['hits']
                        for a, b in zip(nominal, batch)])
        paired[key] = dict(gained=int(np.maximum(gap, 0).sum()), lost=int(np.maximum(-gap, 0).sum()))
    print(mean, stats, paired)
    with (ROOT/'mean.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows, mean=mean.tolist(), stats=stats,
            paired=paired, pins=src.pins(files), cpu=ref.job.cpu()), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()

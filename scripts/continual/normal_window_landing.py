"""CL1672. Retrospective decomposition of the second-contact totals."""
from pathlib import Path
import json
import numpy as np
from .normal_window_score import ROOT, read, pins, cpu_time
from . import normal_window as window, normal_window_audit as audit


def example(observe, r, command, a):
    u = audit.tapes(r, command)
    h = np.stack([observe(window.timing.desynchronize(r['params'], k), u, command['center'])[0]
                  for k in window.timing.TICKS])
    n = window.common.score(window.clean(h).reshape(-1, 16, 5), r['deadline'])[0]
    np.testing.assert_array_equal(n.reshape(37, 3), a['hits'][0])
    h = h[:, :, 1:4]
    valid = (h[..., 3] > 0) & (h[..., 3] < r['deadline'])
    features = dict(lift=1000*h[..., 0], rise=1000*h[..., 1], margin=1000*(.076-h[..., 2]),
                    ms=1000*h[..., 3])
    def summarize(j):
        return {k: [[round(float(fn(s)), 4) for fn in (min, max)] if len(s) else []
                    for i in range(3) for s in [v[valid[:, i, j], i, j]]] for k,v in features.items()}
    return dict(rate=np.array(command['speed'])[[0, 3, 4]].tolist(), active=valid.sum(0).tolist(),
                contacts=[summarize(j) for j in range(3)], hits=n.reshape(37, 3).sum(0).tolist(),
                armFloor=np.array(a['hits'])[:6].min((0, 1)).tolist(),
                gainFloor=np.array(a['hits'])[6:].min(1).tolist())


def main():
    files = [Path(__file__), Path(window.__file__), Path(audit.__file__), window.INPUT]
    data = {}
    archive = {r['seed']: r for r in window.cases() if r['player']=='flex'}
    with window.runtime() as observe:
        for k, fn in [('primary','audit.json.gz'), ('tight','tight_audit.json.gz')]:
            rows = read(fn)
            files.append(ROOT/fn)
            for mode in ('flex', 'carrier'):
                series = [x for x in rows if x['i']==1 and x['mode']==mode and x['contrast']>=5.]
                n = np.array([x['hits'][0] for x in series])
                assert n.max() == (3 if mode == 'flex' else 2)
                data[k+'_'+mode] = dict(stages=[(n>=i).sum((0, 1)).tolist() for i in range(1, 4)],
                   perRelease={x['seed']: y.sum(0).tolist() for x,y in zip(series,n,strict=True)})
        files.append(ROOT/'tight.json.gz')
        for x,a in zip(read('tight.json.gz'), rows, strict=True):
            if x['mode']=='flex' and x['i']==1 and x['seed'] in (166823,166824):
                data[str(x['seed'])] = example(observe, archive[x['seed']], x, a)
                print(x['seed'], data[str(x['seed'])])
    with (ROOT/'landing.json').open('x') as f:
        json.dump(dict(data=data, pins=pins(files), cpu=cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()

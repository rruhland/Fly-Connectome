"""CL1610. Practice CL1600 on two response shapes with the current Ready estimate."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import ready_displacement as estimator, ready_transient_play as prep
from .response_revisit import fit, brake, src, law, fork, ref, exchange

ROOT = Path('artifacts/cl1610_ready_drive')


def features(t, origin, body):
    c, b = t['choice'], t['opening']
    return fit.input_vector(c['originalH'], b['rise']/b['ratio'], body,
                            c['ratio'], origin, c['ratio'] != .55)


def design(e, z, body):
    start = e['r']['start']
    if start is None:
        return e
    active = z['trace'][16+start:16+e['stop']]
    assert len(active) == e['stop']-start
    return dict(e, design=np.stack([features(t, e['origin'], body) for t in active]),
                limit=np.array([7 if t['choice']['period'] is None else 4 for t in active]))


def practice(files, sim, prior):
    report, data = [], []
    for panel, batch, path in fit.prev.batches(files, False):
        files.append(path)
        history = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        for r, z in zip(batch, history, strict=True):
            e = fit.fit.episode(r, z, panel, False)
            fit.fit.check(sim, e)
            u, encoders, _ = prep.preparation(e, z)
            for arm, q in enumerate(encoders):
                body = estimator.Response(prior).follow(u, q)
                p = exchange(r['params']) if arm else np.array(r['params'])
                item = design(dict(e, r=dict(r, params=p)), z, body)
                item['baseline'] = fit.count(item, fit.stress(sim, item, item['tape'][None]))[0]
                report.append(dict(panel=panel, seed=r['seed'], arm=arm, body=body.tolist(),
                                   baseline=item['baseline'].tolist()))
                data.append(item)
    assert len(data) == 112
    return data, report


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), brake.response.PRIOR, *fit.prev.sources(),
             *(Path(m.__file__) for m in (fit, fit.fit, estimator, prep, prep.mem, prep.audit,
                 prep.audit.archive, brake.response, prep.mem.prev.cross_axis))]
    prior = brake.response.Profile().model.w
    with law.runtime(fork) as sim:
        data, records = practice(files, sim, prior)
        init = fit.initial(data)
        model = fit.train(sim, data, init, 'free')
    with (ROOT/'fit.json').open('x') as out:
        json.dump(dict(pins=src.pins(files), initial=init.tolist(), model=model, records=records,
                       cpu=ref.job.cpu()), out, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()

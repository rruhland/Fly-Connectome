"""CL1743 follow-up. Use the same velocity and spin distribution at every setup."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import flight_factors as study
from .flight_factors import ROOT, SOURCE, grade, sim, fork, tilt, score


def product(simulate, rows, index, name, old):
    # Give the original delivery its own index. The call below uses it only
    # for checking that the unmodified archive can be recovered.
    row = rows[index]
    result = study.run(simulate, dict(row, offer=index), rows, name)
    if name in old:
        sl = slice(index//6*6, index//6*6+6)
        for key in ('y', 'powers', 'high'):
            np.testing.assert_array_equal(np.array(result[key])[sl, sl], old[name][key])
    return result


def stats(rows):
    def field(k):
        return np.array([r[k] for r in rows]).reshape(4, 6, 24, 24)
    y = field('y')
    n = field('powers')
    high = field('high')
    later = np.abs(y[:, 1:].mean((2, 3)))
    return dict(**study.decompose(y), powers=n.mean((2, 3)).sum(1).tolist(),
                high=high.mean((2, 3)).sum(1).tolist(),
                later_bias=later.mean(1).tolist(),
                first=n[:, 0].mean((1, 2)).tolist(),
                pairs=(n >= 2).mean((2, 3)).sum(1).tolist(),
                triples=(n >= 3).mean((2, 3)).sum(1).tolist(),
                worst=n.min((2, 3)).sum(1).tolist(),
                errors=study.decompose(y[:, 1:]))


def main():
    local = ROOT/'results.json.gz'
    files = [Path(__file__), Path(study.__file__), SOURCE, ROOT/'COMMON.md', local, sim.CPP,
             fork.CONTACT, Path(tilt.__file__), Path(fork.__file__), Path(grade.__file__)]
    source = json.loads(gzip.decompress(SOURCE.read_bytes()))['rows']
    old = json.loads(gzip.decompress(local.read_bytes()))['data']
    results = {}
    probe = tilt.lateral_probe(fork.source())
    with patch.object(fork, 'source', return_value=probe), fork.runtime() as simulate:
        for k, rows in source.items():
            results[k] = {}
            for m in ('prior', 'adapt', 'both'):
                data = [product(simulate, rows, j, m, old[k]['rows'][j]) for j in range(24)]
                results[k][m] = dict(stats=stats(data), rows=data)
                print(k, m, score.past.job.base.cpu(), flush=True)
    with (ROOT/'common.json.gz').open('xb') as f:
        out = dict(data=results, cpu=score.past.job.base.cpu(), pins=grade.pins(files))
        f.write(gzip.compress(json.dumps(out, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()

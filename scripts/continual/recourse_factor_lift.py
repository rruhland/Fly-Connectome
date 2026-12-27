"""CL1670. Decompose CL1294's approach velocity at each nominal impact."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from .recourse_factor import ROOT, fork, pins, cpu_time
from . import delayed_reach as old


def source():
    cpp = fork.source()
    edits = {
        'hit[1]=std::max(hit[1],p[2]-hit[4]);': '',
        'hit[0]=lift; hit[1]=0; hit[2]=r; hit[3]=now; hit[4]=p[2];':
            '''double vertical=(next[2]-face[2])/dt, normal=dot(next-face,n)/dt;
               hit[0]=speed; hit[1]=vertical-speed; hit[2]=normal-vertical;
               hit[3]=now; hit[4]=-dot(rel,n-n0)/dt;''',
    }
    for old_text, new in edits.items():
        assert cpp.count(old_text) == 1
        cpp = cpp.replace(old_text, new)
    return cpp


def main():
    file = ROOT/'results.json.gz'
    original = old.ROOT/'results.json.gz'
    files = [file, original, Path(__file__), ROOT/'LIFT.md', fork.sim.CPP, fork.CONTACT, Path(fork.__file__)]
    records, histories = [json.loads(gzip.decompress(p.read_bytes()))['rows'] for p in (file, original)]
    cpp = source()
    out = []
    with fork.runtime() as plain, patch.object(fork, 'source', lambda: cpp), fork.runtime() as parts:
        for r, history in zip(records, histories, strict=True):
            assert r['seed'] == history['seed']
            a = r['arms'][0]
            if 'pitch' not in a:
                continue
            u = np.repeat(np.array(history['tape'])[None], 2, axis=0)
            k, end = r['start'], r['stop']
            u[:, k:end, 1:4] = np.array(a['pitch'])[[0, 3]]
            u[:, end:, 1:4] = u[:, end-1:end, 1:4]
            p = history['params']
            y = plain(p, u)[:, :4]
            d = parts(p, u)[:, :4]
            np.testing.assert_allclose(y, np.asarray(a['lifts'])[[0, 3]], atol=1.e-8, rtol=0)
            np.testing.assert_array_equal(y[:, :, 3], d[:, :, 3])
            np.testing.assert_allclose(y[:, :, 0], d[:, :, [0, 1, 2, 4]].sum(2), atol=1.e-9, rtol=0)
            out.append(dict(seed=r['seed'], lift=d[:, :, [0, 1, 2, 4]].tolist()))
    with (ROOT/'lift.json').open('x') as f:
        json.dump(dict(rows=out, pins=pins(files), cpu=cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()

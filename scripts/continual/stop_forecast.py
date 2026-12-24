"""CL887. Learn motion remaining after the current write stream is interrupted."""
import gzip
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import motion_prior as prior

ROOT = Path('artifacts/cl887_stop_forecast')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('carry','reset','frozen','cold','rotated','stationary','cold_reset')


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def episodes():
    for g in range(4):
        for src, role in [(prior.job, 'plain'), (prior, 'temporal')]:
            for j, r in enumerate(x for x in read(src.path(g)) if x['role']==role):
                tape = r['prefix']['prep']+r['trace']
                cuts = [i for i,t in enumerate(tape) if t.get('started') and not t['stopped']]
                yield dict(g=g, seed=r['seed'], j=j, role=role, sign=r['sign'], cuts=cuts), tape


def branches():
    start = process_time()
    data = []
    with subprocess.Popen(['node',str(SCRIPT)], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for meta,tape in episodes():
            inputs = dict(commands=[t['issued'] for t in tape], sign=meta['sign'],
                          alternate=prior.run.alternate(meta['g']), cuts=meta['cuts'])
            p.stdin.write(json.dumps(inputs)+'\n')
            p.stdin.flush()
            result = json.loads(p.stdout.readline())
            np.testing.assert_array_equal(result['measured'], [t['measured'] for t in tape])
            data.append(dict(**meta, q=result['branches']))
            print(meta['role'],meta['seed'],len(meta['cuts']),flush=True)
        p.stdin.close()
    assert p.returncode == 0
    with (ROOT/'branches.json.gz').open('wb') as f:
        f.write(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print('CPU', process_time()-start)


if __name__=='__main__':
    branches()

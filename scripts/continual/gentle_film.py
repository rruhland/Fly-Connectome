"""Reconstruct the CL1668 flexible camera films once for multiple learners."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import drop_timing as timing
from .contact_span import ROOT,src,run,law,fork,ref

CACHE = ROOT/'gentle.json.gz'


def capture():
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(timing.__file__),Path(timing.ref.__file__),
          Path(timing.play.__file__),Path(timing.sim.__file__),timing.sim.CPP,timing.sim.FIT,
          timing.sim.CPP.with_suffix('.cjs'),Path(fork.__file__),fork.CONTACT]
    rows = []
    with fork.runtime() as sim:
        for g in range(4):
            files.extend((timing.play.path(g,'flex'),timing.play.ROOT/f'cost-flex-{g}.json'))
            for r in timing.capture(g,'flex'):
                y = sim(r['params'],np.array(r['tape'])[None])[0]
                a = np.array(r['expected']).reshape(-1,5)
                np.testing.assert_allclose(y[y[:,3]>0],a,atol=1.e-7,rtol=0)
                rows.append(r)
            print(g,ref.job.cpu(),flush=True)
    assert len(rows)==24
    data = dict(rows=rows,cpu=ref.job.cpu(),pins=src.pins(files))
    with CACHE.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


def histories(files):
    data = json.loads(gzip.decompress(CACHE.read_bytes()))
    assert src.pins(list(map(Path,data['pins'])))==data['pins']
    files.extend([Path(__file__),CACHE,run.BASE])
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for g in range(4):
        path = timing.play.path(g,'flex')
        files.append(path)
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        batch = []
        for r,z in zip(data['rows'][6*g:6*g+6],rows,strict=True):
            assert r['group']==g and r['offer']==z['offer']
            e = run.example(r,z,'gentle',True,w)
            p = np.array(r['params'])
            e.update(p=[p],setup=law.calibration('constant',p[109],2.,0.))
            batch.append(e)
        yield batch


if __name__=='__main__':
    capture()

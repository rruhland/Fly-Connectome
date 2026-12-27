"""Reconstruct CL1693 original updating histories for repeated offline scoring."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import response_trial as sim, paired_spin_drive as train
from .paired_spin_drive import ROOT, timing, film, run, src, ref, fit

CACHE = ROOT/'recent.json.gz'


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(sim.__file__),Path(timing.__file__),
             Path(timing.ref.__file__),Path(timing.sim.__file__),timing.sim.CPP,timing.sim.FIT,
             timing.sim.CPP.with_suffix('.cjs'),fit.fork.CONTACT,Path(fit.fork.__file__)]
    data = []
    with patch.object(timing,'play',sim),fit.fork.runtime() as impact:
        for g in range(4):
            files.extend([sim.path(g,'erase'),sim.ROOT/f'cost-erase-{g}.json'])
            for r in timing.capture(g,'erase'):
                h = impact(r['params'],np.array(r['tape'])[None])[0]
                np.testing.assert_allclose(h[h[:,3]>0],np.array(r['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
                data.append(r)
            print(g,len(data),ref.job.cpu(),flush=True)
    assert len(data)==24
    with CACHE.open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=data,pins=src.pins(files),
                                    cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


def histories(files):
    z = json.loads(gzip.decompress(CACHE.read_bytes()))
    assert src.pins(list(map(Path,z['pins'])))==z['pins']
    files.extend([Path(__file__),CACHE,run.BASE,Path(film.__file__)])
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for g in range(4):
        f = sim.path(g,'erase')
        files.append(f)
        traces = json.loads(gzip.decompress(f.read_bytes()))[:-1]
        h = []
        for r,t in zip(z['rows'][6*g:6*g+6],traces,strict=True):
            assert r['seed']==t['seed']
            e = film.example(r,t,'recent',w)
            p = np.array(r['params'])
            e.update(p=[p],setup=fit.law.calibration('constant',p[109],2.,0.))
            h.append(e)
        yield h


def streams(files):
    yield 'switch',fit.films.old.switch(files)
    yield 'gentle',fit.films.film.histories(files)
    yield 'recent',histories(files)


if __name__=='__main__':
    main()

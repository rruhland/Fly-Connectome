"""CL031. Historical actions replayed for attribution only on both fixtures."""
import json
import sys
from pathlib import Path
from time import process_time
import numpy as np

from . import body_transfer as base
from .stand import setup,relocate,verify,read,digest

ROOT = Path('artifacts/cl031_archive_motor')
DATA = ROOT/'replay.npz'
PLAN = ROOT/'PROTOCOL.md'


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    prior = read(base.ROOT/'cases.json')
    assert all(digest(f)==h for f,h in prior['pins'].items())
    a,m,sim,stock = setup(t)
    original = s.L.P.cache._env(stock).engine.predict
    assert a.model.geom('cl026_support').id in sim.second
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    groups += list(s.samples(m))
    records = []
    files = {Path(__file__),PLAN,DATA,base.DATA,base.ROOT/'cases.json',Path(t.D.__file__)}
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,((r,p,w,c,latch),row) in enumerate(zip(groups,prior['rows'],strict=True)):
            assert r['prefix']==row['prefix'] and row['violations']==[[],[]]
            files.add(Path(r['f']))
            d = relocate(a,c)
            verify(a,stock,c,d)
            tapes = t.D.tape(p,w['t'])[None]
            outputs = []
            for b,(arena,engine,cut) in enumerate(((stock,original,c),(a,sim,d))):
                with s.L.P.T.course(arena):
                    obs = s.D.score(arena,engine,cut,latch,tapes)
                    y = bool(obs['legal'][0])
                    stress = np.zeros(2,bool)
                    hit = obs['approach'][0,18]>0
                    if b==0:
                        assert y==bool(r['paid']) and hit==bool(r['touched']), (i,r['panel'],r['paid'],y)
                    if y:
                        for j,dz in enumerate((-.001,.001)):
                            shifted = t.A.shifted(arena,cut,dz)
                            stress[j] = s.D.score(arena,engine,shifted,latch,tapes)['legal'][0]
                    outputs.append(dict(win=y,stress=stress,approach=obs['approach'][0]))
            records.append(dict(**{k:np.stack([v[k] for v in outputs]) for k in outputs[0]},
                                ticks=len(w['ticks']),remaining=len(p['actions'])-w['t']))
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()

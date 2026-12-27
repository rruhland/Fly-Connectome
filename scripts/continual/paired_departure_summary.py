"""CL1771. Aggregate the predeclared gates and describe the paired landings."""
import json
from pathlib import Path

import numpy as np

from . import paired_departure_score as check
from .paired_departure_score import ROOT,src


def geometry(data):
    a = np.stack([r['contact'] for r in data])[:, :, 1, :]
    original = a[:,0,5].reshape(-1,2)
    reached = (a[:,:,2]>0).reshape(-1,2,a.shape[1]).all(1)
    observed = reached[:,0]
    spread = np.abs(original[observed,0]-original[observed,1])*1000
    movement = a[:,:,5].reshape(-1,2,a.shape[1])*1000
    motion = {}
    # Only matched options with both crossing measurements available.
    for j,name in enumerate(check.room.KINDS):
        ids = [k for k,m in enumerate(check.room.MENU,1) if m[0]==name]
        delta = movement[:,:,ids]-movement[:,:,[0]]
        valid = (reached[:,ids]&observed[:,None]) & np.array([
            r['public'][j] is not None for r in data]).reshape(-1,2).all(1)[:,None]
        center = abs(delta.mean(1))
        separate = abs(delta[:,0]-delta[:,1])
        motion[name] = dict(n=int(valid.sum()),mean_center=float(center[valid].mean()),
                            mean_separation_change=float(separate[valid].mean()))
    return dict(n=int(observed.sum()),median_spread_mm=float(np.median(spread)),motion=motion)


def main():
    paths = [ROOT/f'check-{j}.json.gz' for j in range(0,16,4)]
    blocks = [check.read(p) for p in paths]
    cases = [c for b in blocks for c in b['cases']]
    assert [c['index'] for c in cases]==list(range(16))
    rows = [r for c in cases for r in c['rows']]
    cues = []
    for j,name in enumerate(check.room.KINDS):
        at = [(c['obs'],r['public'][j]) for c in cases for r in c['rows'] if r['public'][j] is not None]
        dt = [y-x for x,y in at if x is not None]
        cues.append(dict(name=name,active=len(at),lag=np.percentile(dt,[0,50,100])))
    stats = check.summary(cases)
    data = dict(stats=stats,geometry=geometry(rows),cues=cues,
                identical=sum(c['cmd'] is None for c in cases),
                cpu=sum(b['cpu'] for b in blocks)+check.cpu(),
                pins=src.pins(paths+[Path(__file__),Path(check.__file__)]))
    with (ROOT/'results.json').open('x') as f:
        json.dump(data,f,allow_nan=False,default=lambda v:v.tolist())
        f.write('\n')


if __name__=='__main__':
    main()

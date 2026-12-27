"""CL1701. How far does the observed range extend on fixed CL1532 rays?"""
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from .drive_support_score import ROOT,SMALL,LONG,cycle,public,study,cpu


def fraction(donors,query,tolerance=1.):
    """Maximize a with ||D w - a q||_inf <= tolerance and w on the simplex."""
    n = len(donors)
    matrix = np.column_stack([donors.T,-query])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*',category=OptimizeWarning)
        sol = linprog(np.r_[np.zeros(n),-1.],A_ub=np.vstack((matrix,-matrix)),
                      b_ub=np.full(len(query)*2,tolerance),A_eq=[np.r_[np.ones(n),0.]],
                      b_eq=[1.],bounds=(0.,1.),method='highs-ds',options={'threads':1})
    assert sol.success and abs(matrix@sol.x).max()<=tolerance+study.TOL
    return float(sol.x[-1])


def main():
    base = ROOT/'results.json'
    data = json.loads(base.read_bytes())
    raw,histories,_ = public()
    donors = study.Support(histories)
    for k in ('history','joint'):
        assert donors.hulls[k].distance(np.zeros(donors.hulls[k].data.shape[1]))<=1.
    gains = {r['seed']:np.array(r['params'][31:58]).reshape(3,9)
             for r in json.loads(cycle.PREFIX.read_bytes())['rows']}
    motions = [r for r in json.loads(SMALL.read_bytes())['rows'] if r['model']=='filtered']
    for group in json.loads(LONG.read_bytes())['rows']:
        motions.extend(dict(seed=group['seed'],**r) for r in group['long'])
    rows = []
    for seed in sorted({r['seed'] for r in motions}):
        subset = [r for r in motions if r['seed']==seed]
        for r in (next(r for r in subset if r['period']==6),max(subset,key=lambda r:r['point']['best']/r['weak'])):
            seq = study.periodic(str(seed),np.asarray(r['point']['pitch']).T,gains[seed])
            row = dict(seed=seed,n=r['period'],ratio=r['point']['best']/r['weak'])
            for k in ('history','joint'):
                rays = [fraction(donors.hulls[k].data,x[donors.groups[k]]) for x in seq.matrix()]
                row[k] = dict(values=rays,minimum=min(rays),relative=min(rays)*row['ratio'])
                assert cpu()<9
            assert row['history']['minimum']+study.TOL>=row['joint']['minimum']
            print(seed,r['period'],*[round(row[k]['minimum'],3) for k in ('history','joint')],
                  round(row['joint']['relative'],3))
            rows.append(row)
    pins = data['pins'].copy()
    for p in (base,Path(__file__),ROOT/'RAYS.md'):
        pins[str(p.resolve().relative_to(Path.cwd()))] = sha256(p.read_bytes()).hexdigest()
    assert all(sha256(raw.encode() if ':' in k else Path(k).read_bytes()).hexdigest()==v for k,v in pins.items())
    print('cpu',cpu())
    with (ROOT/'rays.json').open('x') as f:
        json.dump(dict(rows=rows,pins=pins,cpu=cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

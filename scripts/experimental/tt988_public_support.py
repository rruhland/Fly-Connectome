"""How much mixed failure is in the standard player's familiar observation range?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.spatial import cKDTree
from . import tt815_actual_workspace as V,tt982_anticipation as E
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt988_public_support')
PLAN = ROOT/'protocol.json'
U = E.U


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(E.PLAN)
    files = [Path(__file__),E.PLAN,Path(V.__file__),Path(V.A.__file__),V.A.ROUTES,V.A.POSES]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(cases=p['cases'],pins=p['pins'],
        method='Use first 24 TT905 games as reference. Measure fifth '
        'neighbor distance from every approach in the next 24 and '
        'the TT957 and TT969 prior mixed starts to the original set. '
        'Scale as TT976 at onset and +6, optical alone and including '
        'the arm. Report failures above the 95th percentile of the '
        'standard second 24 distribution and misses in the rest. '
        'Actual native contact grid from TT815 including unknowns '
        'for comparison. All results known. This diagnostic uses no '
        'true contact or labels in the familiarity calculation.',
        decision='If at least 70% of mixed faults on visible shots '
        'are outside optical support at +6, prioritize acquiring '
        'movements from a broader training set. Otherwise quantify '
        'residual errors at familiar observations.'))


def collect(fs):
    poses = V.A.calibration()
    data = []
    hits = []
    for i,f in enumerate(fs):
        g = _read(Path(f))
        hits.extend((i,p,y) for _,p,y in V.strikes(g))
        for pt in g['points']:
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                row = dict(launch=pt['card']['id'],leg=k,paid=c['legal'])
                for j in (0,6):
                    r = w['ticks'][j]
                    v = U.H.view(r['x'])
                    if v is None:
                        continue
                    prev = (w['ticks'][j-1] if j else w['pre'][-1])['q']
                    body = U.Body.body(r['q'],prev,r['ref'])
                    row[str(j)] = (np.r_[v,body]/U.R.SCALE).tolist()
                data.append(row)
    assert len(data)==len(hits)
    return data,V.coverage(poses,hits)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    groups,coverage = {},{}
    for k,i,j in [('base',0,24),('standard',24,48),('practice',72,96),('mixed',96,120),('both',72,120)]:
        groups[k],coverage[k] = collect(p['cases'][i:j])
        print(k,{k:v for k,v in coverage[k]['grid'].items() if k!='cells'},flush=True)
    report = {}
    for j in ('0','6'):
        for n in (6,U.R.DIM):
            tree = cKDTree([r[j][:n] for r in groups['base'] if j in r])
            name = f'{j}-{n}'
            result = {}
            for label in ('standard','practice','mixed','both'):
                valid = [r for r in groups[label] if j in r]
                dist = tree.query([r[j][:n] for r in valid],k=5)[0][:,-1]
                if label=='standard':
                    cutoff = float(np.quantile(dist,.95))
                flags = dist>cutoff
                failed = np.array([not r['paid'] for r in valid])
                for r,d in zip(valid,dist):
                    r[name] = float(d)
                result[label] = dict(n=len(valid),missing=len(groups[label])-len(valid),
                    cutoff=cutoff,outside=int(flags.sum()),failures=int(failed.sum()),
                    missed_outside=int((failed&flags).sum()),openings=int((flags&np.array([not r['leg'] for r in valid])).sum()))
            print(name,result['standard'],result['both'])
            report[name] = result
    _write(ROOT/'observations.json.gz',groups)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),coverage=coverage,report=report,
          readings=_hash(ROOT/'observations.json.gz'),cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()

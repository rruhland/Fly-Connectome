"""CL259. Verify the physical effect and behavioral opportunity separately."""
from pathlib import Path
import numpy as np
from . import table_surface_trials as job
from .table_surface_trials import _read,_write,digest,ROOT,LEVELS


def compare(rows,name):
    y = np.array([r[name]['award'] for r in rows])
    hit = np.array([r[name]['hit'] for r in rows])
    assert np.all(hit|~y[:,:,0])
    shifts = np.array([r[name]['delta'] for r in rows])
    nominal = np.array([r['regular']['award'][0][0] for r in rows])
    assert not np.any(shifts[:,:2] if name=='regular' else ~np.isfinite(shifts))
    result = dict(n=len(rows),legal=y[:,:,0].sum(0).tolist(),stable=y.all(2).sum(0).tolist(),
                touched=hit.sum(0).tolist(),branches=int(len(rows)*(y.shape[1]+2)+2*y[:,1:,0].sum()),
                vz_median=float(np.median(shifts[:,5])),vz_range=[float(f(shifts[:,5])) for f in (min,max)],
                lost_nominal=int((nominal&~y[:,0,0]).sum()),added_nominal=int((~nominal&y[:,0,0]).sum()))
    if name!='regular':
        x,z = y[:,0,0],y[:,1,0]
        result.update(ceiling=int((x|z).sum()),rescued=int((~x&z).sum()),displaced=int((x&~z).sum()),
                      missed_both=int((~hit[:,:2].any(1)).sum()))
    return result


def report():
    files = {Path(job.__file__),Path(__file__)}
    rows = []
    cpu = 0.
    for i in range(2):
        f = ROOT/f'panel-{i}.json'
        files.add(f)
        d = _read(f)
        assert all(digest(p)==h for p,h in d['pins'].items()) and d['levels']==LEVELS
        if i:
            assert d['calibration']==cal
        cal = d['calibration']
        rows.append(d['rows'])
        cpu += d['cpu']
    results = {}
    for name in LEVELS:
        a,b,both = (compare(s,name) for s in (*rows,rows[0]+rows[1]))
        if name=='regular':
            assert (a['legal'],b['legal'])==([40],[17]) and both['vz_range']==[0.,0.]
        else:
            both['advance'] = (both['vz_median']*(1 if name=='lively' else -1)>.08 and
                both['legal'][0]<=54 and both['stable'][1]>=both['stable'][0] and
                all(x['legal'][1]>max(x['legal'][0],x['legal'][2]) for x in (a,b)))
        results[name] = dict(A=a,B=b,combined=both)
    return dict(calibration=cal,results=results,cpu=cpu,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    print(data['cpu'],data['calibration'])
    for k,v in data['results'].items():
        print(k,v['A']['legal'],v['B']['legal'],v['combined'])

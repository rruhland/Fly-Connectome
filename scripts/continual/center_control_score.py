"""CL205. Measure contact and reward changes under one learned response."""
from pathlib import Path
from time import process_time
import numpy as np
from . import center_control_trials as trials,impact_contrast as impact
from .center_control_trials import ROOT,DATA,ROLES,digest,_write,_read


def grade(m,s,group,j):
    i = np.flatnonzero(m['group']==group)
    y = m['outcome'][i]
    def change(flag):
        return dict(count=int(flag[:,j].sum()),gain=m['index'][i[flag[:,j]&~flag[:,0]]].tolist(),
                    loss=m['index'][i[~flag[:,j]&flag[:,0]]].tolist())
    hit = m['approach'][i,:,18]==1
    changed = (abs(m['u'][i,j]-m['u'][i,0]).max(axis=(1,2))>1.e-10)
    both = i[changed&hit[:,0]&hit[:,j]]
    r = s['radius']
    delta = (r[both,j]-r[both,0])*1000
    return dict(n=len(i),changed=int(changed.sum()),hit=change(hit),credits=change(y[:,:,0]),
                stable=change(y.all(2)),paired=len(both),closer=int((delta<0).sum()),
                mm=float(np.median(delta)) if len(both) else None)


def report():
    start = process_time()
    meta = ROOT/'checks.json'
    checks = _read(meta)
    assert all(digest(f)==h for f,h in checks['pins'].items())
    with np.load(DATA) as z:
        m = dict(z)
    d,b,rows,files = trials.plans(m['limits'])
    for key in rows[0]:
        np.testing.assert_allclose(np.stack([r[key] for r in rows]),m[key],atol=1.e-10,rtol=0.)
    for key in ('pre','approach','exit','outcome'):
        np.testing.assert_array_equal(m[key][:,0],d[key][m['index'],-1])
    s = impact.measurements(m)
    groups = [{name:grade(m,s,g,j) for j,name in enumerate(ROLES)} for g in (0,1)]
    def passed(p):
        y = p['varied']['credits']
        return (len(y['gain'])>len(y['loss']) and len(y['loss'])<=1
                and p['varied']['stable']['count']>=p['original']['stable']['count'])
    counts = {k:sum(p[k]['credits']['count'] for p in groups) for k in ROLES}
    success = all(map(passed,groups)) and counts['varied']>max(counts['cap'],counts['stock'])
    files.update([meta,DATA,Path(__file__),Path(trials.__file__)])
    return dict(groups=groups,counts=counts,advance=success,cpu=checks['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['counts'],r['cpu'])
    for p in r['groups']:
        for name,v in p.items():
            print(name,v)

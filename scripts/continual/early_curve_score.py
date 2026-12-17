"""CL423. Predict before observing each later crossing."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import early_curve as skill,motion_tempo_trials as prior
from .motion_tempo_trials import job,fit,digest,_read,_write

ROOT = Path('artifacts/cl423_early_curve')


def inputs(panel,m,files):
    src = prior.prior.held if panel else fit.cuts
    rows = []
    for slot in range(4 if panel else 2):
        order = {p['card']['id']:i for i,p,_ in src.points(slot,files)}
        for _,p,t,j,r,h in src.cases(slot,files):
            uid = p['card']['id']
            packets = [v[1] for v in p['obs']]
            c,n = skill.curve(packets[max(0,t-12):t+1])
            f = m.observer.predict(*job.motor.cam.features(h['x']))
            v = job.motor.cam.measurement(packets[t:])
            rows.append(dict(id=uid,i=order[uid],leg=j,first=f.tolist(),curve=c.tolist(),n=n,
                             later=v[1].tolist() if v else None,tick=v[0] if v else None))
    rows.sort(key=lambda r:(r['i'],r['leg']))
    original = []
    for k in (2*panel,2*panel+1):
        p = prior.ROOT/f'case-{k}.json.gz'
        files.add(p)
        original.extend(_read(p)['rows'])
    for r,o in zip(rows,original,strict=True):
        assert (o['id'],o['leg'])==(r['id'],r['leg']) and o['q'][:6]==r['first']
    return rows


def stats(rows):
    read = [r for r in rows if r['later'] is not None]
    metrics = {}
    for k in skill.ROLES:
        d = np.array([np.subtract(r['predictions'][k],r['later'])[:3] for r in read])
        spatial = np.linalg.norm(d*[1.,1.,3.5],axis=1)
        metrics[k] = dict(mm=float(spatial.mean()*1000.),mae=(abs(d).mean(0)*[1000.,1000.,60.]).tolist())
    return dict(n=len(rows),read=len(read),history=sum(r['n']>=7 for r in read),metrics=metrics)


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(skill.__file__),job.motor.BANK}
    files.update(Path(m.__file__) for m in (prior,prior.prior,prior.prior.held,job,job.motor,
                                            job.motor.cam,fit,fit.cuts,fit.cuts.base))
    m = job.motor.Motor(False)
    a,b = [inputs(i,m,files) for i in range(2)]
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    x,y = skill.sequence(b,a),skill.sequence(a,b)
    panels = dict(A=stats(x),B=stats(y),total=stats(x+y),late_A=stats([r for r in x if r['i']>=4]),
                  late_B=stats([r for r in y if r['i']>=4]))
    def mm(p,k):
        return panels[p]['metrics'][k]['mm']
    advance = all(mm(p,'curve')<mm(p,k) for k in ('cue','original','scrambled') for p in ('A','B'))
    advance &= mm('total','curve')<=.95*mm('total','cue')
    return dict(panels=panels,advance=advance,rows=[x,y],cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for k,g in d['panels'].items():
        print(k,g['history'],g['read'],{r:round(v['mm'],2) for r,v in g['metrics'].items()})
    print(d['advance'],d['cpu'])

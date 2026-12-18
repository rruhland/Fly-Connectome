"""CL531. Check the movement prefix and measure the costs of transverse correction."""
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np
from . import face_center as job
from .face_center import ROOT,ROLES,cuts,worker,engine,digest


def summary(rows):
    hit,y,z = [np.array([r[k] for r in rows],bool) for k in ('hit','legal','stable')]
    out = {}
    for j,name in enumerate(ROLES):
        out[name] = dict(contact=int(hit[:,j].sum()),legal=int(y[:,j].sum()),stable=int(z[:,j].sum()),
            saved=int((y[:,j]&~y[:,0]).sum()),lost=int((y[:,0]&~y[:,j]).sum()),
            reliable=int((z[:,j]&~y[:,0]).sum()),misses=int((z[:,j]&~hit[:,0]).sum()),
            displaced=int((z[:,0]&~z[:,j]).sum()))
    return out


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    train = worker.training(files)
    model = job.Face(files)
    rows,costs = [],[]
    cpu = branches = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        src = worker._read(path)
        assert all(digest(k)==v for k,v in src['pins'].items())
        cpu += src['cpu']
        for case,row in zip(cuts.cases(slot,files),src['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (p['card']['id'],j)==(row['id'],row['leg'])
            out = row['outcomes']
            engine.check(p,j,out[0])
            u,info = model.propose(train,p,t,r)
            np.testing.assert_array_equal(row['u'],u)
            assert np.all(u[:,:4]==u[0,:4]) and np.all(u[-1,:info['tick']]==u[0,:info['tick']])
            f = np.asarray(r['choice']['f'])
            ref = np.array(p['obs'][t][3][:5])
            before = perf_counter_ns()
            g = model.geometry(ref,u[0],f)
            if np.linalg.norm(g[0])>.09:
                model.revise(u[0],4,g)
            costs.append((perf_counter_ns()-before)/1e6)
            branches += row['branches']
            rows.append(dict(id=row['id'],leg=j,game=int(s['index'][0]),hit=[v['hit'] for v in out],
                legal=[bool(v['side']) for v in out],stable=[v['stable'] for v in out],
                radius=[v.get('radial') for v in out],**info))
    assert len(rows)==93
    results = {name:summary(part) for name,part in (('all',rows),('first',[r for r in rows if not r['leg']]),
                ('later',[r for r in rows if r['leg']]),('risk',[r for r in rows if r['distance']>.09]))}
    all_rows = results['all']
    assert all_rows['rolling']['legal']==69 and all_rows['rolling']['stable']==64
    s = all_rows['center']
    passed = (s['reliable']>=3 and s['misses']>=1 and s['displaced']==0 and
              all(s['legal']>all_rows[k]['legal'] for k in ('reverse','reference')))
    times = np.percentile(costs,[50,99,100]).tolist()
    print(results['risk'])
    for k,v in all_rows.items():
        print(k,v)
    print(passed,cpu,branches,times)
    worker._write(ROOT/'results.json',dict(passed=passed,summary=results,rows=rows,cpu=cpu,
        branches=branches,read_ms=times,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

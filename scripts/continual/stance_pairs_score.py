"""CL507. Check every rate against each reconstructed absolute reference."""
from pathlib import Path
import sys
import numpy as np
from . import stance_pairs as job, rate_overflow as flags, sustained_sight_score as summary
from .stance_pairs import worker,ROOT,ROLES


def passes(panels,role,key):
    subset = [p[key] for p in panels]
    stats = [s[role] for s in subset]
    if key=='all':
        keep = all(s[role][m]>s['original'][m] for s in subset for m in ('legal','stable'))
    else:
        ids = {uid for s in stats for uid,_ in s['robust_saves']}
        keep = len(ids)>=2 and all(s['robust_saves'] and not s['lost'] for s in stats)
    return bool(keep)


def main():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(flags.__file__),Path(summary.__file__)}
    train = worker.training(files)
    memory = job.load(files)
    _,v,limits = memory
    d = np.max(abs(v[:,0]-v[:,1]),axis=2)
    convergence = [max(np.flatnonzero(r>1.e-10),default=-1)+1 for r in d]
    stride,lo,hi = limits[:,:5]
    panels = []
    cpu = branches = 0
    for k in range(2):
        rows,warning = [],[]
        for slot in (2*k,2*k+1):
            src = ROOT/f'case-{slot}.json.gz'
            files.add(src)
            data = worker._read(src)
            assert all(worker.digest(f)==v for f,v in data['pins'].items())
            cpu += data['cpu']
            for (_,p,t,j,r,_),row in zip(worker.replay.cases(slot,files),data['rows'],strict=True):
                assert (row['id'],row['leg'])==(p['card']['id'],j)
                worker.native.check(p,j,row['outcomes'][0])
                original = worker.replay.command(train,p,t,r)
                np.testing.assert_array_equal(original,row['u'][0])
                start = np.array(p['obs'][t][3][:5])
                f = np.array(r['choice']['f'])
                targets = job.targets(memory,f,start)
                for goal,u in zip(targets,row['u'][1:],strict=True):
                    refs = job.integrate(start,u,limits)
                    np.testing.assert_array_equal(np.clip((goal-refs[:-1])/stride,-.8,.8),u)
                if (flags.options(train,original,p,t,r)!=original).any():
                    warning.append(row)
                branches += row['branches']
                rows.append(row)
        with job.patch.object(summary,'ROLES',ROLES):
            panel = dict(all=summary.summary(rows),flag=summary.summary(warning),n=len(rows),alerts=len(warning))
        for key in ('all','flag'):
            print(k,key,[(name,v['legal'],v['stable'],len(v['saves']),len(v['lost'])) for name,v in panel[key].items()])
        panels.append(panel)
    checks = {}
    for key in ('all','flag'):
        keeps = [r for r in ROLES[1:] if passes(panels,r,key)]
        paired = 'paired' in keeps and all(sum(p[key]['paired'][m]-p[key][r][m] for p in panels)>0
                    for r in ('single','shuffle') for m in ('legal','stable'))
        checks[key] = dict(kept=keeps,paired=paired)
    out = dict(panels=panels,checks=checks,training=len(v),initial_median=float(np.median(d[:,0])),
        convergence=np.percentile(convergence,[0,25,50,75,100]).tolist(),cpu=cpu,branches=branches,
        pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files})
    print(len(v),out['initial_median'],out['convergence'],checks,cpu,branches)
    worker._write(ROOT/'results.json',out)


if __name__=='__main__':
    main()

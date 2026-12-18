"""CL501 and CL502. Separate diagnostic value from native improvement."""
from pathlib import Path
import sys
import numpy as np
from . import rate_overflow as job, sustained_sight_score as grading, live_revision as live
from .rate_overflow import worker


def development(train,files):
    path = live.ROOT/'online/live-0.json.gz'
    files.add(path)
    data = worker._read(path)
    assert all(worker.digest(f)==v for f,v in data['pins'].items())
    flags = []
    n = wins = 0
    for g in data['games']:
        p, = g['points']
        for j,r in enumerate(g['requests']):
            if r['revision']['length']<=4:
                continue
            t = r['tick']
            u = worker.replay.command(train,p,t,r)
            q = np.r_[r['choice']['f'],r['choice']['key']]
            _,d,flag = job.overflow(job.raw(*train,q),round(r['clock']))
            n += 1
            wins += int(j<g['returns'])
            if flag:
                flags.append(dict(id=p['card']['id'],leg=j,debt=d.tolist(),won=j<g['returns']))
    return dict(n=n,wins=wins,flags=flags)


def report(braking=False):
    trial = job
    if braking:
        from . import encoder_brake as trial
    ROOT,ROLES = trial.ROOT,trial.ROLES
    stride = worker.native.motor.Motor(False).limits[0,:5]
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(trial.__file__),Path(job.__file__),Path(grading.__file__),Path(live.__file__)}
    train = worker.training(files)
    dev = development(train,files)
    print('development',dev['n'],dev['wins'],len(dev['flags']),sum(r['won'] for r in dev['flags']))
    panels = []
    cpu = branches = 0
    for k in range(2):
        rows,flags = [],[]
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
                if braking:
                    u = trial.options(train,original,p,t,r,stride)
                    front = round(r['clock'])//2
                    assert (u[:,:front]==original[:front]).all()
                else:
                    u = job.options(train,original,p,t,r)
                assert (u[:,round(r['clock'])-4:]==original[round(r['clock'])-4:]).all()
                np.testing.assert_array_equal(u,row['u'])
                branches += row['branches']
                if (u!=original).any():
                    flags.append(dict(id=row['id'],leg=j,outcomes=row['outcomes']))
                rows.append(row)
        # Reuse the scoring formula with this study's action labels.
        with job.patch.object(grading,'ROLES',ROLES):
            stats = grading.summary(rows)
        panels.append(dict(n=len(rows),stats=stats,flags=flags))
        print(len(rows),len(flags),[(k,v['legal'],v['stable'],v['robust_saves']) for k,v in stats.items()])
    def passes(k):
        ids = {uid for p in panels for uid,j in p['stats'][k]['robust_saves']}
        return len(ids)>=2 and all(not p['stats'][k]['lost'] for p in panels) and all(
            all(p['stats'][k][m]>p['stats']['original'][m] for p in panels) and
            all(sum(p['stats'][k][m]-p['stats'][control][m] for p in panels)>0
                for control in (('reverse','command') if braking else ('reverse',))) for m in ('legal','stable'))
    retained = [k for k in ROLES[1:3] if passes(k)]
    result = dict(development=dev,panels=panels,retained=retained,cpu=cpu,branches=branches,
                  pins={str(f.resolve().relative_to(Path.cwd())):worker.digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    print(retained,branches,cpu)


if __name__=='__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--braking',action='store_true')
    report(cli.parse_args().braking)

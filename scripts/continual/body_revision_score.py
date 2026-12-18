"""Check paired actions, folds and public inputs at revision."""
from pathlib import Path
import sys
import numpy as np
from . import body_revision as job
from .body_revision import ROOT,ROLES,worker,teacher,digest,_read,_write


def score(rows,k):
    totals = dict(hit=0,legal=0,stable=0,changed=0)
    corrected,lost,robust = [],[],[]
    error = []
    for row,t,z in rows:
        uid = [row['id'],row['leg']]
        orig,v = row['outcomes'][0],row['outcomes'][k]
        totals['hit'] += v['hit']
        totals['legal'] += bool(v['side'])
        totals['stable'] += v['stable']
        totals['changed'] += row['u'][0]!=row['u'][k]
        error.append(np.linalg.norm(t-(z[k-1] if k else 0.)))
        if v['side'] and not orig['side']:
            corrected.append(uid)
            if v['stable']:
                robust.append(uid)
        if orig['side'] and not v['side']:
            lost.append(uid)
    return dict(**totals,error=float(np.mean(error)),saved=corrected,lost=lost,robust=robust)


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__),Path(teacher.__file__)}
    warm = job.prepare(files)
    train = worker.training(files)
    m = worker.native.motor.Motor(False)
    folds = {}
    panels = [[],[]]
    cpu = 0.
    branches = 0
    for slot in range(4):
        paths = [r/f'case-{slot}.json.gz' for r in (ROOT,teacher.ROOT)]
        files.update(paths)
        data,target = map(_read,paths)
        for d in data,target:
            assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += data['cpu']
        for cut,row,raw,old,goal in zip(worker.replay.cases(slot,files),data['rows'],data['coefficients'],
                                       target['rows'],target['coefficients'],strict=True):
            _,p,t,j,r,h = cut
            uid = p['card']['id']
            assert uid==row['id']==old['id'] and j==row['leg']==old['leg']
            assert row['outcomes'][0]==old['outcomes'][0]
            if uid not in folds:
                folds[uid] = job.fit(warm,uid)
            u = worker.replay.command(train,p,t,r)
            stop = round(r['clock'])-14
            x = job.features(r,u,p['obs'][:t+stop+1],t,m.limits)
            z = job.revise(folds[uid],x)
            np.testing.assert_array_equal(z,raw)
            moves = teacher.movement(u,r['clock'],m.limits[0,:5],z)
            np.testing.assert_array_equal(row['u'],moves)
            assert np.all(moves[:,:stop]==u[:stop])
            panels[slot//2].append((row,np.array(goal[0]),z))
            branches += row['branches']
    assert len(folds)==24
    stats = [{key:score(rows,i) for i,key in enumerate(ROLES)} for rows in panels]
    for panel in stats:
        for key,v in panel.items():
            print(key,v['legal'],v['stable'],v['changed'],round(v['error'],3),len(v['saved']),len(v['lost']),len(v['robust']))
    passed = all(g['sense']['legal']>g['original']['legal'] and g['sense']['stable']>=g['original']['stable'] for g in stats)
    passed &= all(sum(g['sense'][m]-g[k][m] for g in stats)>0 for k in ROLES[2:] for m in ('legal','stable'))
    print(cpu,branches,passed)
    _write(ROOT/'results.json',dict(stats=stats,cpu=cpu,branches=branches,passed=passed,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

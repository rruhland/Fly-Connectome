"""CL623. Verify all reads and learned partitions on a held combination."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import factor_recall as trial
from .factor_recall import ROOT,ROLES,job,worker,digest,previous


def describe(rows):
    out = {}
    for i,k in enumerate(ROLES):
        y = np.array([r['legal'][i] for r in rows])
        x = np.array([r['errors'][i] for r in rows])
        out[k] = dict(legal=int(y.sum()),error=x.mean(0).tolist())
        grouped = {}
        for r in rows:
            diff = int(r['legal'][5])-int(r['legal'][i])
            grouped[r['id']] = grouped.get(r['id'],0)+diff
        v = np.array([r['legal'][5] for r in rows])
        out[k].update(saved_by_factor=int((v&~y).sum()),lost_by_factor=int((y&~v).sum()),
                      without_best=sum(grouped.values())-max(0,max(grouped.values())))
    return out


def score(rows):
    panels = {}
    for name,v in [('known',False),('novel',True)]:
        group = [r for r in rows if r['novel']==v]
        panels[name] = describe(group)
        for p,n in enumerate((98,42)):
            subset = [r for r in group if r['slot']//2==p]
            assert len(subset)==n
            panels[name+str(p)] = describe(subset)
    x = panels['novel']
    predict = x['factor4']['error'][2]<min(x[k]['error'][2] for k in ('whole4','factor3'))
    behavior = (x['whole4']['without_best']>0 and
                x['factor4']['legal']>max(x[k]['legal'] for k in ('whole4','factor3','permute')) and
                all(p['factor4']['legal']>=p['whole4']['legal'] for p in (panels['novel0'],panels['novel1'])))
    retain = panels['known']['factor4']['legal']>=panels['known']['whole3']['legal']-2
    return dict(summary=panels,predicted=predict,behavior=behavior,retained=retain,
                passed=predict and behavior and retain)


def report():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    limits = job.engine.motor.Motor(False).limits
    rows,elapsed,lessons = [],[],[]
    train = worker.training(files)
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        old = previous.ROOT/path.name
        files.update((path,old))
        data,ref = map(worker._read,(path,old))
        assert all(digest(k)==v for obj in (data,ref) for k,v in obj['pins'].items())
        cpu += data['cpu']
        bank = []
        for (practice,index,case),r in zip(job.cases(slot,files),data['rows'],strict=True):
            _,p,_,leg,request,h = case
            assert (p['card']['id'],practice,index)==(r['id'],r['practice'],r['index'])
            probes = job.actors(slot,practice,index,case,train,limits,bank)
            for i,a in enumerate(probes):
                np.testing.assert_array_equal(r['q'][i][0],h['q'])
                q = np.array(r['q'][i])[:r['steps'][i]]
                u = [a(k,z,None) for k,z in enumerate(q)]
                np.testing.assert_array_equal(u,r['u'][i][:len(u)])
                assert a.log==r['logs'][i]
            if practice:
                if index<3:
                    assert all(r[k]==ref['rows'][index][k] for k in ('id','side','logs','q','u'))
                a, = probes
                bank.append(a.reader.write())
                lessons.append(dict(id=r['id'],slot=slot,index=index,legal=bool(r['side'][0]),
                                    gains=a.strength.tolist(),stored=job.GRID[bank[-1].argmax(0)].tolist(),
                                    partition=trial.infer(bank)))
                continue
            oldrow = ref['rows'][index+3]
            assert r['id']==oldrow['id']
            job.engine.check(p,leg,dict(side=r['side'][0],hit=r['hit'][0]))
            for novel,profile in enumerate(trial.settings(slot,index)):
                j = novel*len(ROLES)
                if np.array_equal(profile,trial.old_settings(slot,index)[novel]):
                    for new,old_i in [(0,0),(1,2),(2,3)]:
                        assert all(r[key][j+new]==oldrow[key][j+old_i] for key in ('side','hit','u'))
                errors = []
                for i,k in enumerate(ROLES,j):
                    if k=='factor4':
                        elapsed.extend(r['elapsed'][i])
                    if k!='original':
                        np.testing.assert_allclose(r['logs'][i][0][0],probes[i].tape[job.K],rtol=0,atol=1.e-12)
                    errors.append([float(np.abs(np.subtract(r['logs'][i][step][1][1:4],profile[1:4])).mean())
                           for step in (0,1,3,7)] if k!='original' else [0.]*4)
                rows.append(dict(slot=slot,id=r['id'],leg=leg,novel=bool(novel),strength=profile.tolist(),
                                 errors=errors,legal=list(map(bool,r['side'][j:j+len(ROLES)]))))
    assert len(rows)==280 and len({(r['id'],r['leg']) for r in rows})==140
    assert len(lessons)==len({r['id'] for r in lessons})==16
    assert not {r['id'] for r in lessons}&{r['id'] for r in rows}
    result = score(rows)
    for name,group in result['summary'].items():
        print(name,[(k,v['legal'],round(v['error'][2],3)) for k,v in group.items()])
    latency = dict(calls=len(elapsed),ms=(np.percentile(elapsed,[50,99,100])/1.e6).tolist(),
                   late=int(np.sum(np.array(elapsed)>1.e9/60)))
    print(result['predicted'],result['behavior'],result['retained'],latency)
    worker._write(ROOT/'results.json',dict(rows=rows,lessons=lessons,latency=latency,**result,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with trial.context():
        report()

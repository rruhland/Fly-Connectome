"""CL622. Reconstruct the fully observed motor probe and group by prior launch."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import visible_recall as trial, joint_recall_score as earlier
from .visible_recall import ROOT,job,worker,digest
from .joint_recall import ROLES,engine


def score(rows):
    panels = {}
    for name,v in [('known',False),('novel',True)]:
        group = [r for r in rows if r['novel']==v]
        panels[name] = earlier.describe(group)
        for p,n in enumerate((98,42)):
            subset = [r for r in group if r['slot']//2==p]
            assert len(subset)==n
            panels[name+str(p)] = earlier.describe(subset)
    grouped = {}
    for r in rows:
        if not r['novel']:
            key = r['id']
            grouped[key] = grouped.get(key,0)+int(r['out']['recall']['legal'])-int(r['out']['independent']['legal'])
    without = sum(grouped.values())-max(0,max(grouped.values()))
    predict = all(p['recall']['error'][2]<min(p[k]['error'][2] for k in ('independent','swapped'))
                  for p in (panels['known0'],panels['known1']))
    behavior = (without>0 and panels['known']['recall']['legal']>panels['known']['swapped']['legal']
                and all(p['recall']['legal']>=p['independent']['legal']
                        for p in (panels['known0'],panels['known1'])))
    return dict(summary=panels,without_best=without,predicted=predict,behavior=behavior,passed=predict and behavior)


def report():
    start = process_time()
    files = {Path(__file__),Path(earlier.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    limits = engine.motor.Motor(False).limits
    rows,elapsed,lessons = [],[],[]
    train = worker.training(files)
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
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
                a, = probes
                bank.append(a.reader.write())
                lessons.append(dict(id=r['id'],slot=slot,index=index,legal=bool(r['side'][0]),
                                    gains=a.strength.tolist(),stored=job.GRID[bank[-1].argmax(0)].tolist()))
                continue
            engine.check(p,leg,dict(side=r['side'][0],hit=r['hit'][0]))
            for novel,profile in enumerate(job.settings(slot,index)):
                out = {}
                j = novel*len(ROLES)
                for i,key in enumerate(ROLES,j):
                    if key=='recall':
                        elapsed.extend(r['elapsed'][i])
                    if key not in ('original','informed'):
                        np.testing.assert_allclose(r['logs'][i][0][0],probes[i].tape[job.K],rtol=0,atol=1.e-12)
                    err = [float(np.abs(np.subtract(r['logs'][i][k][1][1:4],profile[1:4])).mean())
                           for k in (0,1,3,7)] if key!='original' else [0.]*4
                    out[key] = dict(legal=bool(r['side'][i]),hit=bool(r['hit'][i]),err=err)
                same = np.array_equal(profile[[0,4]],job.profiles(slot)[0][[0,4]])
                out.update(matching=out['ab' if same else 'cb'],other=out['cb' if same else 'ab'])
                rows.append(dict(slot=slot,id=r['id'],leg=leg,novel=bool(novel),strength=profile.tolist(),out=out))
    assert len(rows)==280 and len({(r['id'],r['leg']) for r in rows})==140
    assert len(lessons)==len({r['id'] for r in lessons})==12
    assert not {r['id'] for r in lessons}&{r['id'] for r in rows}
    result = score(rows)
    for name,group in result['summary'].items():
        print(name,[(k,v['legal'],round(v['error'][2],3)) for k,v in group.items()])
    latency = dict(calls=len(elapsed),ms=(np.percentile(elapsed,[50,99,100])/1.e6).tolist(),
                   late=int(np.sum(np.array(elapsed)>1.e9/60)))
    print(result['predicted'],result['behavior'],result['without_best'],latency)
    worker._write(ROOT/'results.json',dict(rows=rows,lessons=lessons,latency=latency,**result,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with trial.context():
        report()

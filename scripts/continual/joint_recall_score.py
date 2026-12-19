"""CL621. Verify the counterbalanced interventions and score before middle-axis sensing."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import joint_recall as job
from .joint_recall import ROOT,ROLES,K,MASK,engine,worker,digest


def describe(rows):
    keys = list(ROLES)+['matching','other']
    out = {}
    for key in keys:
        y = np.array([r['out'][key]['legal'] for r in rows])
        z = np.array([r['out']['independent']['legal'] for r in rows])
        x = np.array([r['out'][key]['err'] for r in rows])
        out[key] = dict(legal=int(y.sum()),saved=int((y&~z).sum()),lost=int((~y&z).sum()),
                        error=x.mean(0).tolist(),hits=sum(r['out'][key]['hit'] for r in rows))
    return out


def score(rows):
    totals = {}
    for name,v in [('known',False),('novel',True)]:
        group = [r for r in rows if r['novel']==v]
        totals[name] = describe(group)
        for p in range(2):
            half = [r for r in group if r['slot']//2==p]
            assert len(half)==24
            totals[name+str(p)] = describe(half)
    def improvement(name,k):
        return totals[name]['recall']['legal']-totals[name][k]['legal']
    prediction = all(g['recall']['error'][-1]<min(g[k]['error'][-1] for k in ('independent','swapped'))
                     for g in (totals['known0'],totals['known1']))
    behavior = (improvement('known','independent')>=2 and improvement('known','swapped')>0 and
                min(improvement(f'known{p}','independent') for p in range(2))>=0)
    return dict(summary=totals,predicted=prediction,behavior=behavior,passed=prediction and behavior)


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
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
            assert (p['card']['id'],practice,index)==(r['id'],r['practice'],r['index']) and leg==0
            probes = job.actors(slot,practice,index,case,train,limits,bank)
            for i,a in enumerate(probes):
                np.testing.assert_array_equal(r['q'][i][0],h['q'])
                u = []
                for k,q in enumerate(r['q'][i][:r['steps'][i]]):
                    z = np.array(q)
                    if not practice and K<=k<K+MASK:
                        z[1:4] = 1.e5
                    u.append(a(k,z,None))
                np.testing.assert_array_equal(u,r['u'][i][:len(u)])
                assert a.log==r['logs'][i]
            if practice:
                a, = probes
                bank.append(a.reader.write())
                lessons.append(dict(id=r['id'],slot=slot,index=index,legal=bool(r['side'][0]),
                                    gains=a.strength.tolist(),stored=job.GRID[bank[-1].argmax(0)].tolist()))
                continue
            engine.check(p,0,dict(side=r['side'][0],hit=r['hit'][0]))
            for novel,profile in enumerate(job.settings(slot,index)):
                out = {}
                j = novel*len(ROLES)
                for i,key in enumerate(ROLES,j):
                    if key=='recall':
                        elapsed.extend(r['elapsed'][i])
                    if key not in ('original','informed'):
                        np.testing.assert_allclose(r['logs'][i][0][0],probes[i].tape[K],rtol=0,atol=1.e-12)
                    err = [float(np.abs(np.subtract(r['logs'][i][k][1][1:4],profile[1:4])).mean())
                           for k in (0,1,3,MASK-1)] if key!='original' else [0.]*4
                    out[key] = dict(legal=bool(r['side'][i]),hit=bool(r['hit'][i]),err=err)
                # Select history for the analysis only, by the familiar visible pair.
                same = np.array_equal(profile[[0,4]],job.profiles(slot)[0][[0,4]])
                out.update(matching=out['ab' if same else 'cb'],other=out['cb' if same else 'ab'])
                rows.append(dict(slot=slot,id=r['id'],novel=bool(novel),strength=profile.tolist(),out=out))
    assert len(rows)==96 and len({r['id'] for r in rows})==48
    assert len(lessons)==len({r['id'] for r in lessons})==12
    assert not {r['id'] for r in lessons}&{r['id'] for r in rows}
    result = score(rows)
    for name,group in result['summary'].items():
        print(name,[(k,v['legal'],round(v['error'][-1],3)) for k,v in group.items()])
    latency = dict(calls=len(elapsed),ms=(np.percentile(elapsed,[50,99,100])/1.e6).tolist(),
                   late=int(np.sum(np.array(elapsed)>1.e9/60)))
    print(result['predicted'],result['behavior'],latency)
    worker._write(ROOT/'results.json',dict(rows=rows,lessons=lessons,latency=latency,**result,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()

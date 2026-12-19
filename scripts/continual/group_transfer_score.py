"""CL624. Check the active reference and all matched adaptation arms."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import group_transfer as trial, factor_recall_score as prior, rolling_mode_score as panel
from .group_transfer import ROOT,ALLOCATION,ROLES,job,worker,digest,memory
from .rolling_mode_score import review


def baseline(files):
    files.update((ALLOCATION,ROOT/'sources.json.gz'))
    files.update(Path(m.__file__) for m in (panel,review,review.checks,review.checks.audit,
        review.checks.audit.audit,review.checks.earlier,review.checks.audit.timing))
    allocation = worker._read(ALLOCATION)
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    assert all(digest(k)==v for k,v in worker._read(ROOT/'sources.json.gz').items())
    games,cost = review.verify(ROOT,'online',0,files)
    assert [g['points'][0]['card'] for g in games]==allocation['deck']['assessment']
    stats = review.summary(games)
    details = panel.audit(games,'online')
    details['short'] = review.feedback(games,'online')
    assert details['counts']['replies']==stats['total']-stats['opponent_misses']
    print('baseline',*(stats[k] for k in ('scores','total','median','max','zeros','opponent_misses')))
    return dict(stats=stats,details=details),cost


def score(rows):
    panels = {}
    for name,flag in [('known',False),('novel',True)]:
        group = [r for r in rows if r['novel']==flag]
        panels[name] = prior.describe(group)
        for j in range(2):
            panels[name+'half'+str(j)] = prior.describe([r for r in group if r['game']//12==j])
        for j in range(4):
            panels[name+'stream'+str(j)] = prior.describe([r for r in group if r['slot']==j])
    x,y = panels['novel'],panels['known']
    predict = x['factor4']['error'][2]<min(x[k]['error'][2] for k in ('whole4','factor3'))
    behavior = (x['whole4']['without_best']>0 and
                x['factor4']['legal']>max(x[k]['legal'] for k in ('whole4','factor3','permute','independent')) and
                all(p['factor4']['legal']>=p['whole4']['legal'] for p in (panels['novelhalf0'],panels['novelhalf1'])))
    retain = y['factor4']['legal']>=y['whole3']['legal']-2
    return dict(summary=panels,predicted=predict,behavior=behavior,retained=retain,
                passed=predict and behavior and retain)


def report():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),Path(prior.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    active,cpu = baseline(files)
    limits = job.engine.motor.Motor(False).limits
    rows,elapsed,lessons = [],[],[]
    train = worker.training(files)
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']+worker._read(ROOT/f'cuts-{slot}.json')['cpu']
        bank = []
        for (practice,index,case),r in zip(job.cases(slot,files),data['rows'],strict=True):
            s,p,_,leg,_,h = case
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
                                    gains=a.strength.tolist(),stored=job.GRID[bank[-1].argmax(0)].tolist(),
                                    partition=memory.infer(bank)))
                continue
            game = int(s['index'][0])
            assert game%4==slot and len(bank)==4
            for novel,profile in enumerate(trial.settings(slot,index)):
                j = novel*len(ROLES)
                job.engine.check(p,leg,dict(side=r['side'][j],hit=r['hit'][j]))
                errors = []
                for i,k in enumerate(ROLES,j):
                    if k=='factor4':
                        elapsed.extend(r['elapsed'][i])
                    if k!='original':
                        np.testing.assert_allclose(r['logs'][i][0][0],probes[i].tape[job.K],rtol=0,atol=1.e-12)
                    errors.append([float(np.abs(np.subtract(r['logs'][i][step][1],profile)).mean())
                           for step in (0,1,3,7)] if k!='original' else [0.]*4)
                rows.append(dict(slot=slot,id=game,launch=r['id'],game=game,leg=leg,novel=bool(novel),
                    strength=profile.tolist(),errors=errors,legal=list(map(bool,r['side'][j:j+len(ROLES)]))))
    n = active['stats']['total']+24
    assert len(rows)==2*n and len({(r['game'],r['launch'],r['leg']) for r in rows})==n
    assert len(lessons)==len({r['id'] for r in lessons})==16
    assert not {r['id'] for r in lessons}&{r['launch'] for r in rows}
    result = score(rows)
    for name,group in result['summary'].items():
        print(name,[(k,v['legal'],round(v['error'][2],3)) for k,v in group.items()])
    assert result['summary']['known']['original']['legal']==active['stats']['total']
    latency = dict(calls=len(elapsed),ms=(np.percentile(elapsed,[50,99,100])/1.e6).tolist(),
                   late=int(np.sum(np.array(elapsed)>1.e9/60)))
    print(result['predicted'],result['behavior'],result['retained'],latency)
    worker._write(ROOT/'results.json',dict(rows=rows,lessons=lessons,latency=latency,baseline=active,**result,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with trial.context():
        report()

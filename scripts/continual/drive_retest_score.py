"""CL619. Rebuild each held decision, including carry and reset under each mapping."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import drive_retest as job, drive_motion_score as analysis
from .drive_retest import ROOT,ROLES,trial,model,cuts,worker,digest,roster
from .drive_filter import engine


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',Path(analysis.__file__),
             Path(analysis.previous.__file__),roster.ROOT/'results.json'}
    baseline = worker._read(roster.ROOT/'results.json')['rows']
    expected = {(r['panel'],r['id'],r['leg']):r['paid'] for r in baseline}
    last = worker._read(model.ROOT/'results.json')['rows']
    assert not {v['id'] for v in last}&{v['id'] for v in baseline}
    rows = []
    cost = {k:[] for k in analysis.ACTIVE}
    limits = engine.motor.Motor(False).limits
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        prepared = trial.prepare(files)
        stream = job.stream(slot,len(data['rows']))
        previous = None
        for case,r,setting in zip(roster.cases(slot,files),data['rows'],stream,strict=True):
            _,p,t,j,request,h = case
            assert (p['card']['id'],j)==(r['id'],r['leg'])
            assert (r['block'],r['pos'],r['strength'])==setting
            assert bool(r['side'][0])==expected.pop((slot//2,r['id'],j))
            engine.check(p,j,dict(side=r['side'][0],hit=r['hit'][0]))
            actors = trial.attempts(prepared,p,t,request,limits,r['strength'])
            for i,a in enumerate(actors):
                np.testing.assert_array_equal(r['q'][i][0],h['q'])
                u = [a(k,np.array(r['q'][i][k]),None) for k in range(r['steps'][i])]
                np.testing.assert_array_equal(u,r['u'][i][:len(u)])
            logs = trial.finish(actors,prepared[2])
            for k,a,b in zip(ROLES,logs,r['logs'],strict=True):
                assert a['sent']==b['sent'] and a['estimates']==b['estimates']
                if k in cost:
                    cost[k].extend(b['elapsed'])
            rows.append(dict(slot=slot,legal=[bool(v) for v in r['side']],
                        switch=(previous is not None and previous!=r['strength']),
                        estimates={k:a['estimates'] for k,a in zip(ROLES,logs) if k in cost},
                        **{k:r[k] for k in ('id','leg','hit','block','pos','strength')}))
            previous = r['strength']
    assert not expected and len(rows)==188
    groups = {'all':rows,'normal':[r for r in rows if r['strength']==1.],
              'low':[r for r in rows if r['strength']<1.],'high':[r for r in rows if r['strength']>1.]}
    for i in range(2):
        group = [r for r in rows if r['slot']//2==i]
        groups[f'panel{i}'] = group
        groups[f'normal{i}'] = [r for r in group if r['strength']==1.]
    groups['changed'] = groups['low']+groups['high']
    groups['switch'] = [r for r in groups['changed'] if r['switch']]
    groups['repeat'] = [r for r in groups['changed'] if not r['switch']]
    groups['restored'] = [r for r in groups['normal'] if r['switch']]
    summary = {k:analysis.stats(g) for k,g in groups.items()}
    def s(group,role='carry'):
        return summary[group]['roles'][role]
    passed = (min(s(k)['delta'] for k in ('panel0','panel1','low','high'))>0 and
              s('all')['delta']>=6 and s('all')['other']>0 and
              max(s(k)['lost'] for k in ('normal0','normal1'))<=2 and
              s('changed')['error'][3]<s('changed')['error'][0])
    latency = {k:dict(n=len(v),ms=(np.percentile(v,[50,99,100])/1.e6).tolist(),
                      over=int(np.sum(np.array(v)>1.e9/60))) for k,v in cost.items()}
    print(passed,latency)
    for k,g in summary.items():
        print(k,g['n'],[v['legal'] for v in g['roles'].values()],s(k)['saved'],s(k)['lost'],
              np.round(s(k)['error'],3),np.round(s(k,'reset')['error'],3))
    worker._write(ROOT/'results.json',dict(rows=rows,roles=ROLES,summary=summary,passed=passed,
        latency=latency,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with job.context():
        report()

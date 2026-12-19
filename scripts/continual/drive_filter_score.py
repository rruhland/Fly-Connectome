"""CL617. Replay each actor under its own encoder history and held command strength."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import drive_filter as job
from .drive_filter import ROOT,ROLES,worker,cuts,digest,engine

ACTIVE = ('carry','reset','uniform')


def stats(rows):
    out = {}
    for i,k in enumerate(ROLES):
        y = np.array([r['legal'][i] for r in rows])
        diff = y.astype(int)-np.array([r['legal'][1] for r in rows])
        games = {}
        for r,d in zip(rows,diff):
            games[r['id']] = games.get(r['id'],0)+int(d)
        s = dict(legal=int(y.sum()),saved=int((diff>0).sum()),lost=int((diff<0).sum()),
                 hit=sum(bool(r['hit'][i]) for r in rows),delta=int(diff.sum()),
                 other=int(diff.sum())-max([0,*games.values()]))
        if k in ACTIVE:
            s['error'] = [float(np.mean([abs(r['estimates'][k][min(j,len(r['estimates'][k])-1)]-r['strength'])
                                      for r in rows])) for j in (0,1,3,7)]
        out[k] = s
    return dict(n=len(rows),roles=out)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    rows,cost = [],[]
    limits = engine.motor.Motor(False).limits
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        prepared = job.prepare(files)
        for case,r,expected in zip(cuts.cases(slot,files),data['rows'],job.stream(slot,len(data['rows'])),strict=True):
            _,p,t,j,request,h = case
            assert (p['card']['id'],j)==(r['id'],r['leg'])
            assert (r['block'],r['pos'],r['strength'])==expected
            engine.check(p,j,dict(side=r['side'][0],hit=r['hit'][0]))
            actors = job.attempts(prepared,p,t,request,limits,r['strength'])
            for i,a in enumerate(actors):
                np.testing.assert_array_equal(r['q'][i][0],h['q'])
                u = [a(k,np.array(r['q'][i][k]),None) for k in range(r['steps'][i])]
                np.testing.assert_array_equal(u,r['u'][i][:len(u)])
            logs = job.finish(actors,prepared[2])
            for k,a,b in zip(ROLES,logs,r['logs'],strict=True):
                assert a['sent']==b['sent'] and a['estimates']==b['estimates']
                if k=='carry':
                    cost.extend(b['elapsed'])
            rows.append(dict(slot=slot,legal=[bool(v) for v in r['side']],
                        estimates={k:a['estimates'] for k,a in zip(ROLES,logs) if k in ACTIVE},
                        **{k:r[k] for k in ('id','leg','hit','block','pos','strength')}))
    assert len(rows)==93 and len({r['id'] for r in rows})==24
    groups = {'all':rows,'normal':[r for r in rows if r['strength']==1.],
              'low':[r for r in rows if r['strength']<1.],'high':[r for r in rows if r['strength']>1.]}
    groups.update({f'block{i}':[r for r in rows if r['block']==i] for i in range(5)})
    groups['changed'] = groups['low']+groups['high']
    groups['switch'] = [r for r in groups['changed'] if not r['pos']]
    groups['repeat'] = [r for r in groups['changed'] if r['pos']]
    summary = {k:stats(g) for k,g in groups.items()}
    def s(group,role='carry'):
        return summary[group]['roles'][role]
    assert s('all','original')['legal']==69
    adapted = (min(s(k)['delta'] for k in ('low','high'))>0 and s('all')['delta']>=6 and
               s('all')['other']>0 and s('normal')['lost']<=2)
    carried = (s('changed')['legal']>max(s('changed',k)['legal'] for k in ('reset','uniform'))
               and s('repeat')['error'][1]<s('repeat','reset')['error'][1]
               and s('block4')['legal']>=s('block4','reset')['legal'])
    latency = (np.percentile(cost,[50,99,100])/1.e6).tolist()
    print(adapted,carried,latency)
    for k,g in summary.items():
        print(k,g['n'],[v['legal'] for v in g['roles'].values()],s(k)['saved'],s(k)['lost'],
              np.round(s(k)['error'],3),np.round(s(k,'reset')['error'],3))
    worker._write(ROOT/'results.json',dict(rows=rows,roles=ROLES,summary=summary,calibration=[x.tolist() for x in prepared[0]],
        adapted=adapted,carried=carried,cycles=len(cost),latency=latency,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

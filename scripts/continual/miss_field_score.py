"""CL539. Check causal arrival of every lesson and reproduce the native intervention."""
from pathlib import Path
import sys
import numpy as np
from . import miss_field as job,optic_departure
from .miss_field import ROOT,ROLES,cuts,worker,digest,engine


def report():
    sys.setrecursionlimit(6000)
    opt = optic_departure.ROOT/'results.json'
    files = {Path(__file__),opt,ROOT/'PROTOCOL.md'}
    earlier = {(r['game'],r['leg']):r for r in worker._read(opt)['rows']}
    train = worker.training(files)
    choices = job.stream(files)
    rows = []
    cpu = branches = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for (s,p,t,j,r,h),row in zip(cuts.cases(slot,files),d['rows'],strict=True):
            i = int(s['index'][0])
            before = earlier[i,j]
            assert (p['card']['id'],j)==(row['id'],row['leg'])==(before['launch'],j)
            out = row['outcomes']
            engine.check(p,j,out[0])
            updates,n,(won,turned,error) = choices[i,j]
            assert won==bool(out[0]['side'])==before['won']
            assert turned==('error' in before)
            u = job.propose(train,p,t,r,updates)
            np.testing.assert_array_equal(u,row['u'])
            if not j:
                np.testing.assert_array_equal(u[2],u[4])
            rows.append(dict(game=i,id=row['id'],leg=j,n=n,turned=turned,error=error.tolist(),
               updates={k:v.tolist() for k,v in updates.items()},legal=[bool(v['side']) for v in out],
               stable=[v['stable'] for v in out],hit=[v['hit'] for v in out],
               vs_base=(u!=u[0]).any((1,2)).tolist(),vs_carry=(u!=u[1]).any((1,2)).tolist()))
            branches += row['branches']
    rows.sort(key=lambda r:(r['game'],r['leg']))
    assert [row['n'] for row in rows]==list(range(93))
    y,z,h,a,b = (np.asarray([r[k] for r in rows]) for k in ('legal','stable','hit','vs_base','vs_carry'))
    early = np.asarray([r['game']<12 for r in rows])
    opened = np.asarray([r['leg']==0 for r in rows])
    miss = np.asarray([not r['turned'] for r in rows])
    assert y[:,0].sum()==69 and z[:,0].sum()==64 and miss.sum()==13
    scores = {}
    for j,name in enumerate(ROLES):
        stats = dict(legal=int(y[:,j].sum()),stable=int(z[:,j].sum()),contact=int(h[:,j].sum()),
            opened=int(y[opened,j].sum()),saved=int((y[:,j]&~y[:,0]).sum()),lost=int((~y[:,j]&y[:,0]).sum()),
            missing=int(y[miss,j].sum()),changed=int(a[:,j].sum()),vs_carry=int(b[:,j].sum()),
            halves=[int(y[m,j].sum()) for m in (early,~early)])
        print(name,stats)
        scores[name] = stats
    c = scores['carry']
    passed = (c['legal']>=72 and c['stable']>=64 and c['missing']>=2 and c['legal']>scores['reset']['legal']
              and all(a>b for a,b in zip(c['halves'],scores['frozen']['halves'])))
    print(passed,cpu,branches)
    worker._write(ROOT/'results.json',dict(rows=rows,summary=scores,passed=passed,cpu=cpu,branches=branches,
       pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

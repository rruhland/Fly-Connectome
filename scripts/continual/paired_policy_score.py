"""CL547. Verify training and test commits against their own encoders."""
from pathlib import Path
import sys
import numpy as np
from . import paired_policy as job, return_memory_score as earlier
from .paired_policy import trial, worker, engine, ROLES, ROOT, digest


def reissue(r,actors,limits,h,start):
    stride,lo,hi = limits[:,:5]
    u = np.asarray(r['u'])
    for i,act in enumerate(actors):
        ref = np.array(start[:5])
        for j in range(r['steps'][i]):
            q = np.array(r['q'][i][j])
            if not j:
                np.testing.assert_array_equal(q,h['q'][:5])
            np.testing.assert_array_equal(act(j,q,ref),u[i,j])
            ref = np.clip(ref+stride*u[i,j],lo,hi)


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__),Path(trial.__file__),Path(earlier.__file__)}
    bank = job.Bank(body.Arm(),files)
    limits = engine.motor.Motor(False).limits
    practice,rows = [],[]
    cycles = 0
    cpu = 0.
    for slot in range(4):
        for train in (True,False):
            path = ROOT/(('train' if train else 'case')+f'-{slot}.json.gz')
            files.add(path)
            data = worker._read(path)
            assert all(digest(k)==v for k,v in data['pins'].items())
            cpu += data['cpu']
            cases = (job.practice if train else trial.cuts).cases(slot,files)
            for (s,p,t,j,r,h),item in zip(cases,data['rows'],strict=True):
                assert (p['card']['id'],j)==(item['id'],item['leg'])
                cycles += sum(item['steps'])
                if train:
                    x = np.array(item['x'])
                    actors = [job.policy(bank.arm,bank.model,h,r['sign'],w)
                              for w in np.vstack((np.zeros(job.D),x,-x))]
                    practice.append(item['awards'])
                else:
                    assert item['id'] not in bank.ids
                    key = np.r_[r['choice']['f'],r['choice']['key']]
                    np.testing.assert_array_equal(key,item['key'])
                    actions = trial.cuts.command(bank.train,p,t,r)
                    actors = bank.policies(key,h,actions)
                    engine.check(p,j,dict(hit=item['hit'][0],side=item['side'][0]))
                    a = np.asarray(item['awards'])
                    rows.append(dict(game=int(s['index'][0]),leg=j,legal=a[:,0].tolist(),
                                     stable=a.all(1).tolist(),id=item['id']))
                reissue(item,actors,limits,h,s["ref"])
    totals = {k:np.sum([v[k] for v in rows],axis=0).tolist() for k in ('legal','stable')}
    # The unchanged inverse is the CL544 arm.
    benchmark = trial.ROOT/'results.json'
    files.add(benchmark)
    labels = {(v['id'],v['leg']):v['awards'][-1] for v in worker._read(benchmark)['rows']}
    for r in rows:
        old = labels[r['id'],r['leg']]
        assert r['legal'][1]==old[0] and r['stable'][1]==all(old)
    assert len(rows)==93 and len(practice)==70 and totals['legal'][0]==69
    d = {k:earlier.compare(rows,2,i) for i,k in enumerate(ROLES) if i!=2}
    passed = all(d[k]['delta']>0 and d[k]['stable']>0 for k in ('baseline','reverse','shuffled'))
    b = d['baseline']
    passed = passed and min(b['halves'])>0 and b['without_best']>0 and b['openings']>=0
    a = np.asarray(practice)
    count = int(np.count_nonzero(a[:,1:3]!=a[:,3:5]))
    print(cpu,cycles,count,totals,d,passed)
    worker._write(ROOT/'results.json',dict(cpu=cpu,cycles=cycles,informative=count,rows=rows,totals=totals,
        training=a.sum(0).tolist(),w=bank.w.tolist(),comparisons=d,passed=passed,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

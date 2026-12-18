"""CL550. Reissue all rates from the recorded branch-specific observations."""
from pathlib import Path
import sys
import numpy as np
from . import effect_credit as job,paired_policy_score as proof
from .effect_credit import trial,worker,engine,ROOT,ROLES,digest


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    old = trial.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),Path(trial.__file__),Path(proof.__file__),
             Path(proof.earlier.__file__),old}
    historical = {(r['id'],r['leg']):r['awards'][:2] for r in worker._read(old)['rows']}
    bank = job.Bank(body.Arm(),files)
    limits = engine.motor.Motor(False).limits
    rows = []
    cycles = cpu = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for (s,p,t,j,r,h),item in zip(trial.cuts.cases(slot,files),d['rows'],strict=True):
            assert (item['id'],item['leg'],item['game'])==(p['card']['id'],j,int(s['index'][0]))
            assert item['id'] not in bank.ids
            key = np.r_[r['choice']['f'],r['choice']['key']]
            np.testing.assert_array_equal(key,item['key'])
            a = np.array(item['awards'])
            np.testing.assert_array_equal(a[:2],historical[item['id'],j])
            actions = trial.cuts.command(bank.train,p,t,r)
            proof.reissue(item,bank.policies(key,h,actions),limits,h,s['ref'])
            cycles += sum(item['steps'])
            u = np.asarray(item['u'])
            n = min(item['steps'][1],item['steps'][3])
            change = np.max(abs(u[1,:n]-u[3,:n]))
            rows.append(dict(id=item['id'],game=item['game'],leg=j,legal=a[:,0].tolist(),
                             stable=a.all(1).tolist(),hit=item['hit'],peak=float(change)))
    totals = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('legal','stable','hit')}
    assert len(rows)==93 and totals['legal'][:2]==[69,65]
    d = {k:proof.earlier.compare(rows,3,i) for i,k in enumerate(ROLES) if i!=3}
    b = d['feedback']
    passed = all(d[k]['delta']>0 and d[k]['stable']>0 for k in ('feedback','shuffled'))
    passed = passed and d['rolling']['delta']>0 and min(b['halves'])>0 and b['without_best']>0 and b['openings']>=0
    print(cpu,cycles,totals,d,passed)
    worker._write(ROOT/'results.json',dict(cpu=cpu,cycles=cycles,rows=rows,totals=totals,comparisons=d,
        passed=passed,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

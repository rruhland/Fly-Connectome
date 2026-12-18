"""Verify and summarize factual and alternative native actions."""
from pathlib import Path
import sys
import numpy as np
from . import feedback_forks as trial
from .feedback_forks import ROLES, ROOT, worker, cuts, engine, digest


def stats(rows):
    a = np.array([r['awards'] for r in rows])
    y = a[:,:,0]
    z = a.all(axis=2)
    hit = np.array([r['hit'] for r in rows])
    base = y[:,0]
    def describe(legal, stable, touch):
        return dict(legal=int(legal.sum()),stable=int(stable.sum()),hit=int(touch.sum()),
                    saves=int((~base&legal).sum()),displaced=int((base&~legal).sum()),
                    reliable=int((~base&stable).sum()),miss=int((~hit[:,0]&stable).sum()))
    by = {k:describe(y[:,i],z[:,i],hit[:,i]) for i,k in enumerate(ROLES)}
    by['union'] = describe(y.any(1),z.any(1),hit.any(1))
    return by


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__), Path(trial.__file__)}
    bank = trial.Bank(body.Arm(),files)
    engine_limits = engine.motor.Motor(False).limits[:,:5]
    rows = []
    cpu = branches = cycles = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==h for k,h in data['pins'].items())
        cpu += data['cpu']
        for case,r in zip(cuts.cases(slot,files), data['rows'], strict=True):
            s,p,t,j,request,h = case
            assert (int(s['index'][0]),p['card']['id'],j)==(r['game'],r['id'],r['leg'])
            awards = np.asarray(r['awards'])
            assert np.array_equal(awards[:,0],np.asarray(r['side'])!=0)
            engine.check(p,j,dict(side=r['side'][0],hit=r['hit'][0]))
            key = np.r_[request['choice']['f'],request['choice']['key']]
            np.testing.assert_array_equal(r['key'], key)
            tape = cuts.command(bank.train,p,t,request)
            actions = np.asarray(r['u'])
            for i,act in enumerate(bank.policies(key,h,tape)):
                ref = np.array(s['ref'][:5])
                stride,lo,hi = engine_limits
                for k in range(r['steps'][i]):
                    q = np.asarray(r['q'][i][k])
                    if k==0:
                        np.testing.assert_array_equal(q,h['q'])
                    u = act(k,q,ref)
                    np.testing.assert_array_equal(u,actions[i,k])
                    ref = np.clip(ref+stride*u,lo,hi)
                    cycles += 1
            branches += len(actions)+2*int(awards[:,0].sum())
            rows.append({k:v for k,v in r.items() if k not in ('u','q')})
    rows.sort(key=lambda v:(v['game'],v['leg']))
    assert len(rows)==93 and len({r['id'] for r in rows})==24
    scores = {k:stats(values) for k,values in (('all',rows),
        ('early',[r for r in rows if r['game']<12]),('late',[r for r in rows if r['game']>=12]),
        ('first',[r for r in rows if not r['leg']]))}
    assert scores['all']['rolling']['legal']==69 and scores['all']['rolling']['stable']==64
    passed = scores['all']['union']['reliable']>=6 and all(
        scores[k]['union']['reliable']>=2 for k in ('early','late'))
    for k,item in scores['all'].items():
        print(k,item)
    print(passed, cpu, branches, cycles, [scores[k]['union']['reliable'] for k in ('early','late')])
    worker._write(ROOT/'results.json',dict(passed=passed,rows=rows,scores=scores,cpu=cpu,branches=branches,
                 cycles=cycles,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__ == '__main__':
    report()

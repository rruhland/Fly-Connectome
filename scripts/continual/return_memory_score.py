"""CL546. Verify post-drop behavior with the same supplied table cue."""
from pathlib import Path
import sys
import numpy as np
from . import return_memory as job
from .return_memory import ROOT,ROLES,trial,digest,worker


def compare(rows,left,right):
    y = np.array([r['legal'] for r in rows])
    stable = np.array([r['stable'] for r in rows])
    game = np.array([r['game'] for r in rows])
    opening = np.array([r['leg']==0 for r in rows])
    delta = y[:,left].astype(int)-y[:,right]
    means = np.bincount(game,weights=delta,minlength=24)
    return dict(saves=int((delta>0).sum()),displaced=int((delta<0).sum()),delta=int(delta.sum()),
        halves=[int(means[:12].sum()),int(means[12:].sum())],without_best=int(delta.sum()-max(0,means.max())),
        openings=int(delta[opening].sum()),stable=int(stable[:,left].sum()-stable[:,right].sum()))


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__),Path(trial.__file__)}
    bank = job.Bank(body.Arm(),files)
    stride,lo,hi = trial.engine.motor.Motor(False).limits[:,:5]
    rows = []
    cpu = cycles = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        for (s,p,t,j,r,h),case in zip(trial.cuts.cases(slot,files),data['rows'],strict=True):
            assert (case['id'],case['game'],case['leg'])==(p['card']['id'],int(s['index'][0]),j)
            legal = np.array(case['awards'])
            trial.engine.check(p,j,dict(side=case['side'][0],hit=case['hit'][0]))
            key = np.r_[r['choice']['f'],r['choice']['key']]
            np.testing.assert_array_equal(key,case['key'])
            actors = bank.policies(key,h,trial.cuts.command(bank.train,p,t,r))
            u = np.asarray(case['u'])
            refs = np.zeros_like(u)
            for i,act in enumerate(actors):
                ref = np.array(s['ref'][:5])
                for k in range(case['steps'][i]):
                    q = np.asarray(case['q'][i][k])
                    np.testing.assert_array_equal(act(k,q,ref),u[i,k])
                    ref = np.clip(ref+stride*u[i,k],lo,hi)
                    refs[i,k] = ref
                    cycles += 1
            changes = {}
            for i in (2,3):
                n = min(case['steps'][i],case['steps'][1])
                a,b = refs[i,:n],refs[1,:n]
                scale = job.drop.study.interface.pulses.PERIOD
                changes[ROLES[i]] = dict(changed=bool((u[i,:n]!=u[1,:n]).any()),
                    maximum=float(np.max(abs(a-b))/scale),
                    rounded=bool((np.rint(a/scale)!=np.rint(b/scale)).any()))
            rows.append(dict(id=case['id'],game=case['game'],leg=j,stable=legal.all(1).tolist(),
                             legal=legal[:,0].tolist(),changes=changes))
    rows.sort(key=lambda r:(r['game'],r['leg']))
    assert len(rows)==93 and sum(r['legal'][0] for r in rows)==69
    totals = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('legal','stable')}
    cold = compare(rows,1,4)
    acquired = cold['without_best']>0 and min(cold['halves'])>0
    post = {}
    for i in (2,3):
        d = compare(rows,i,1)
        changes = [r['changes'][ROLES[i]] for r in rows]
        d.update(interference=d['delta'] < -2 or d['stable'] < -2 or d['openings'] < 0,
                 changed=sum(c['changed'] for c in changes),rounded=sum(c['rounded'] for c in changes),
                 peak=max(c['maximum'] for c in changes))
        post[ROLES[i]] = d
    pairs = [p.n for p in bank.models]
    print(cpu,cycles,pairs,totals,cold,acquired,post)
    worker._write(ROOT/'results.json',dict(pairs=pairs,rows=rows,totals=totals,cold=cold,acquired=acquired,
        post=post,cpu=cpu,cycles=cycles,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__ == '__main__':
    report()

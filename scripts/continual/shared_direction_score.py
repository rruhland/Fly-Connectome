"""CL553. Reconstruct commanded rates and compare matched award differences."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_direction as job, paired_policy_score as check
from .shared_direction import prior,ROOT,N
from .paired_policy import inverse,worker,digest,engine


def contrast(panel):
    a,b = np.asarray(panel)
    dot = a@b
    rng = np.random.default_rng(553)
    null = rng.permuted(np.tile(b,(10000,1)),axis=1)@a
    p = float((1+(null>=dot-1.e-12).sum())/(1+len(null)))
    return dict(panel=[a.tolist(),b.tolist()],dot=float(dot),p=p,passed=bool(dot>0 and p<=.05),
                same=int(np.sum(a*b>1.e-12)),flipped=int(np.sum(a*b< -1.e-12)))


def analyze(rows,kind):
    panels = []
    for i in (0,1):
        groups = {}
        for r in rows:
            if r['panel']==i:
                g = groups.setdefault(r['id'],[])
                assert len(g)==r['leg']
                g.append(r['difference'])
        assert len(groups)==16
        if kind=='all':
            samples = [np.mean(a,axis=0) for a in groups.values()]
        else:
            samples = [a[int(kind=='reply')] for a in groups.values() if len(a)>1]
        panels.append(samples)
    return dict(contrast([np.mean(s,axis=0) for s in panels]),n=list(map(len,panels)))


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(m.__file__) for m in (job,prior,check,body)}
    files.update([Path(__file__),ROOT/'PROTOCOL.md'])
    limits = engine.motor.Motor(False).limits
    model,ids,_ = inverse.train(files)
    arm = body.Arm()
    x = job.directions()
    np.testing.assert_allclose(x@x.T,np.eye(N)*prior.D,atol=1.e-12)
    rows = []
    cpu = cycles = 0
    for i in range(4):
        path = ROOT/f'train-{i}.json.gz'
        old = prior.ROOT/path.name
        files.update([path,old])
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for (s,p,_,j,r,h),item,prev in zip(prior.practice.cases(i,files),d['rows'],worker._read(old)['rows'],strict=True):
            assert item['id']==prev['id']==p['card']['id'] and item['leg']==prev['leg']==j
            assert item['awards'][0]==prev['awards'][0]
            np.testing.assert_array_equal(item['u'][0],prev['u'][0])
            np.testing.assert_array_equal(x,item['x'])
            actors = [prior.policy(arm,model,h,r['sign'],w) for w in np.vstack((np.zeros(prior.D),x,-x))]
            check.reissue(item,actors,limits,h,s['ref'])
            cycles += sum(item['steps'])
            y = np.asarray(item['awards'],int)
            rows.append(dict(panel=i//2,id=item['id'],leg=j,awards=item['awards'],
                             difference=(y[1:N+1]-y[N+1:]).tolist()))
    assert len(rows)==70 and {r['id'] for r in rows}==ids
    info = int(np.count_nonzero([r['difference'] for r in rows]))
    summary = {k:analyze(rows,k) for k in ('all','opening','reply')}
    cpu += process_time()-start
    print(info,cycles,cpu,summary)
    worker._write(ROOT/'results.json',dict(rows=rows,summary=summary,informative=info,cycles=cycles,cpu=cpu,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

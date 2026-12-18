"""CL536. Compare full action support on matched original decision states."""
from pathlib import Path
import sys
import numpy as np
from . import mirror_memory as job, optic_departure
from .mirror_memory import cuts,worker,engine,digest,ROOT


def summary(rows):
    y,z,h = (np.array([r[k] for r in rows]) for k in ('legal','stable','hit'))
    base = y[:,0]
    def score(mask):
        return dict(legal=int(y[:,mask].any(1).sum()),stable=int(z[:,mask].any(1).sum()),
            rescued=int((~base&z[:,mask].any(1)).sum()),miss=int((~h[:,0]&z[:,mask].any(1)).sum()),
            hit=int(h[:,mask].any(1).sum()))
    out = {k:score(slice(1+3*i,4+3*i)) for i,k in enumerate(job.FAMILIES)}
    out.update(rolling=score(slice(1)),union=score(slice(None)))
    out['beyond'] = int((~base&~z[:,1:4].any(1)&z[:,4:].any(1)).sum())
    return out


def report():
    sys.setrecursionlimit(6000)
    optical = optic_departure.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',optical}
    readable = {(r['launch'],r['leg']):'error' in r for r in worker._read(optical)['rows']}
    train = worker.training(files)
    limits = engine.motor.Motor(False).limits
    rows,changed = [],[]
    cpu = branches = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        src = worker._read(path)
        assert all(digest(k)==v for k,v in src['pins'].items())
        cpu += src['cpu']
        for case,row in zip(cuts.cases(slot,files),src['rows'],strict=True):
            s,p,t,j,r,h = case
            assert (p['card']['id'],j)==(row['id'],row['leg'])
            ref = np.asarray(h['ref'][:5])
            np.testing.assert_allclose(ref,s['ref'][:5],atol=1.e-10,rtol=0.)
            actual = job.effective(train,ref,limits)[1]
            changed.append(int((np.abs(actual-train[1])>1.e-9).sum()))
            out = row['outcomes']
            engine.check(p,j,out[0])
            u = job.propose(train,limits,p,t,r)
            np.testing.assert_array_equal(row['u'],u)
            assert out[0]==out[2+r['choice']['key']]
            branches += row['branches']
            rows.append(dict(id=row['id'],leg=j,game=int(s['index'][0]),cue=r['choice']['f'],
              readable=readable[row['id'],j],preference=r['choice']['key'],hit=[v['hit'] for v in out],
              legal=[bool(v['side']) for v in out],stable=[v['stable'] for v in out]))
    rows.sort(key=lambda r:(r['game'],r['leg']))
    assert len(rows)==93 and sum(not r['readable'] for r in rows)==13
    groups = {k:summary(sel) for k,sel in (('all',rows),('open',[r for r in rows if not r['leg']]),
            ('later',[r for r in rows if r['leg']]),('missing',[r for r in rows if not r['readable']]))}
    y = np.array([r['legal'] for r in rows])
    z = np.array([r['stable'] for r in rows])
    assert y[:,0].sum()==69 and z[:,0].sum()==64
    passed = groups['all']['union']['rescued']>=6 and groups['all']['beyond']>=2
    print(groups['all'],groups['missing']['union'])
    print(y.sum(0),z.sum(0))
    counts = [min(changed),max(changed),train[1].size]
    print(passed,cpu,branches,counts)
    worker._write(ROOT/'results.json',dict(passed=passed,groups=groups,rows=rows,cpu=cpu,changed=counts,
        branches=branches,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

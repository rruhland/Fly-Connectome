"""CL590. Test actual angular change at paired contacts before learning labels."""
from pathlib import Path
import sys
import numpy as np
from . import face_rotation as job, paired_rosters as roster
from .face_rotation import ROOT,worker,cuts,digest,engine


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__),roster.ROOT/'results.json'}
    train = worker.training(files)
    limits = engine.motor.Motor(False).limits
    arm = body.Arm()
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        for case,row in zip(cuts.cases(slot,files),d['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            u = cuts.command(train,p,t,r)
            np.testing.assert_array_equal(job.issue(arm,limits,p['obs'][t][3],u,r['clock']),row.pop('u'))
            actual = p['placements']['delivered'][j]
            assert row['award'][0][0]==actual['near_landed']
            assert (row['rate'][0][0]>=0)==(actual['near_contact'] is not None)
            rows.append(row)
    assert len(rows)==93
    assert not {r['id'] for r in rows}&{r['id'] for r in worker._read(roster.ROOT/'results.json')['rows']}
    rate = np.array([r['rate'] for r in rows])
    award = np.array([r['award'] for r in rows])
    wins = award[:,:,0]
    stable = award.all(2)
    saves = (~wins[:,0]&stable[:,1:3].any(1))
    differences = []
    for j in range(len(job.DOSES)):
        common = (rate[:,0,0]>=0)&(rate[:,j,0]>=0)
        delta = rate[common,j,0]-rate[common,0,0]
        differences.append(dict(n=len(delta),median=float(np.median(delta)),
            reduced=int((delta<0).sum()),gained=int((wins[:,j]&~wins[:,0]).sum()),
            displaced=int((wins[:,0]&~wins[:,j]).sum())))
    passed = bool(saves.sum()>=3 and differences[2]['median']<0)
    result = dict(doses=job.DOSES,legal=wins.sum(0).tolist(),stable=stable.sum(0).tolist(),
                  saves=[r['id'] for r,k in zip(rows,saves) if k],differences=differences,cpu=cpu,passed=passed)
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

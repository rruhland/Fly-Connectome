"""CL559. Reissue feedback on all early branches and check travel at tick 20."""
from pathlib import Path
import json
import sys
from time import process_time
import numpy as np
from . import pan_lead as job, paired_policy_score as proof, return_memory_score as old
from .pan_lead import ROOT, LEAD, trial, worker, digest, engine, ROLES, prefix


def yaw_error(f,n):
    outward = np.array([-f[0],.68+1.53])/.65
    d = outward-np.asarray(f[3:5])
    yaw = np.arctan2(n[:,0],n[:,1])
    return abs((yaw-np.arctan2(*d)+np.pi/2)%np.pi-np.pi/2)


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    baseline = trial.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),Path(proof.__file__),Path(old.__file__),baseline}
    train = worker.training(files)
    limits = engine.motor.Motor(False).limits
    ratio = job.gain(arm)
    labels = {(r['id'],r['leg']):r['awards'][0] for r in worker._read(baseline)['rows']}
    rows = []
    cpu = cycles = 0
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']+worker._read(ROOT/f'cuts-{i}.json')['cpu']
        assert ratio==d['ratio']
        for (s,p,t,j,r,h),item in zip(prefix.cases(i,files),d['rows'],strict=True):
            assert (int(s['index'][0]),p['card']['id'],j)==(item['game'],item['id'],item['leg'])
            a = np.tile(labels.pop((item['id'],j)),(len(ROLES),1))
            side = job.signal(h['x'])
            assert item['signal']==side
            row = {k:item[k] for k in ('id','leg','game','signal')}
            if side:
                tape = job.inputs(p,t,r,train)
                actors = [job.control(role,side,tape,limits,ratio) for role in ROLES]
                proof.reissue(item,actors,limits,h,s['ref'])
                cycles += sum(item['steps'])
                np.testing.assert_array_equal(a[0],item['awards'][0])
                a = np.asarray(item['awards'])
                row['hit'] = item['hit']
            f = r['choice']['f']
            if j>0 and abs(f[0])>.25 and f[2]<.35:
                assert side and min(item['steps'])>20+LEAD and not a[0,0]
                q = np.asarray(item['q'])[:,20+LEAD,:5]
                row['travel'] = (side*(q[:,0]-q[0,0])).tolist()
                row['error'] = yaw_error(f,arm.pose(q)[:,3:]).tolist()
            row.update(legal=a[:,0].tolist(),stable=a.all(axis=1).tolist())
            rows.append(row)
    special = [r for r in rows if 'travel' in r]
    assert len(special)==4 and not labels and len(rows)==93
    changes = {k:old.compare(rows,1,i) for i,k in enumerate(ROLES) if i!=1}
    totals = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('legal','stable')}
    counts = {k:np.sum([r[k] for r in special],axis=0).tolist() for k in ('hit','legal','stable')}
    yaw = np.median([r['error'] for r in special],axis=0).tolist()
    travel = sum(r['travel'][1]>=.10 for r in special)
    passed = travel>=3 and yaw[1]<=yaw[0] and counts['stable'][1]>=2 and all(
        changes[k]['delta']>0 for k in ('rolling','delayed'))
    result = dict(passed=passed,cycles=cycles,ratio=float(ratio),roles=ROLES,cpu=cpu+process_time()-start,
        triggered=sum(bool(r['signal']) for r in rows),changes=changes,totals=totals,fast=counts,
        travel=travel,yaw=yaw)
    print(result)
    result.update(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

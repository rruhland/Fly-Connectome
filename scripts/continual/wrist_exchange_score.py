"""CL524. Reissue without the current write's encoder and inspect timing."""
import json
from pathlib import Path
import numpy as np
from . import wrist_exchange as job, scatter_score as compare
from .wrist_exchange import prior,study,ROOT
from .scatter_score import check


def reissue(data,score,role,transform=prior.transform,base=None,factor=None):
    early = job.Earlier(transform(role,study.build,base,factor))
    def masked(x,q):
        if early.tick and not early.tick%2:
            q = np.full_like(q,np.nan)
        return early.step(x,q)
    stats = compare.grade(data,score,data,masked,study.snapshot.restore().stride)
    stats['stop'] = early.stop
    return stats


def contrast(a,b):
    x,y = a['record'],b['record']
    def different(left,right):
        return next((i for i,(v,w) in enumerate(zip(left,right)) if v!=w),None)
    optical = different([r[0] for r in x['history']],[r[0] for r in y['history']])
    action = different(x['tape']['actions'],y['tape']['actions'])
    return dict(optical=optical,action=action)


def report():
    files = {Path(__file__)}
    files.update(Path(m.__file__) for m in (job,prior,check,check.audit,compare))
    rows = []
    cpu = 0.
    for i,slot in enumerate((0,1,4,5)):
        paths = [root/f'{role}-{slot}.json.gz' for root,role in
                ((ROOT,'online'),(prior.ROOT,'online'),(prior.ROOT,'hold'))]
        files.update(paths)
        (data,score),(ref,baseline),(hold,stationary) = map(check.audit.load,paths)
        assert all(ref[k]==data[k]==hold[k] for k in ('release','condition','rig','profile_sha256','case'))
        assert [data['release'],data['condition']]==json.loads(json.dumps(prior.condition(i)))
        r = reissue(data,score,'online')
        r.update(**contrast(data,ref),baseline=baseline[0],stationary=stationary[0])
        rows.append(r)
        cpu += data['cpu']
        print(i,r)
    now = [r['flights'] for r in rows]
    old = [r['baseline'] for r in rows]
    passed = all(r['flights']>=3 and r['flights']>r['stationary'] for r in rows) and (
        sum(now)>=.75*sum(old) and all(sum(now[i:i+2])>=.6*sum(old[i:i+2]) for i in (0,2)))
    print(passed,now,old,cpu)
    out = dict(rows=rows,passed=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

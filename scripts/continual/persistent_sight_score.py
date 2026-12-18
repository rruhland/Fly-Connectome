"""CL497. Score optical transfer and check independent external-tick reissue."""
from pathlib import Path
import json
import numpy as np
from . import persistent_sight as job, six_seconds_score as check
from .persistent_sight import ROOT,ROLES,motor,learn


def report():
    files = {Path(m.__file__) for m in (job,motor,check,check.audit,learn,learn.skill)}
    prior = learn.warm()
    cpu = 0.
    rows = []
    for i in range(2):
        panel = {}
        for role in (*ROLES,'raw'):
            path = (ROOT/f'{role}-{i}.json.gz' if role!='raw' else motor.ROOT/f'online-{i}.json.gz')
            files.add(path)
            data,score = check.audit.load(path)
            if role!='raw':
                assert data['role']==role
                cpu += data['cpu']
            if role=='online':
                ref = data
            assert all(ref[k]==data[k] for k in ('case','condition','profile_sha256','rig','release'))
            t = check.audit.inputs(ref,data)
            r = data['record']
            model = learn.start(role,prior)
            command = job.filtered(motor.Deferred(motor.study.build('online',None,None)).step,model)
            for (x,q,*_),u in zip(r['history'],r['tape']['actions'],strict=True):
                np.testing.assert_array_equal(command(None if x is None else np.asarray(x),np.asarray(q)),u[:5])
            stats = check.inspect(data,score,motor.study.snapshot.restore().stride)
            stats.update(first_change=t if t<min(len(r['history']),len(ref['record']['history'])) else None,
                         end_n=model.model.n)
            panel[role] = stats
            print(i,role,stats['flights'],stats['first_change'],stats['peak'],stats['end_n'])
        rows.append(panel)
    def benefits(role):
        return [r['online']['flights']-r[role]['flights'] for r in rows]
    passed = all(sum(benefits(k))>0 for k in ('raw','cold','half')) and min(benefits('raw'))>=0
    learned = sum(benefits('frozen'))>0 and min(benefits('frozen'))>=0
    result = dict(rows=rows,passed=passed,learned=learned,cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):learn.digest(f) for f in files})
    print(passed,learned,cpu)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()

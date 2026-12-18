"""CL499. Reissue commands against fixed public readings and compare first writes."""
from pathlib import Path
import json
import numpy as np
from . import optical_retest as job, six_seconds_score as check
from .optical_retest import ROOT,ROLES,learn,motor


def report():
    files = {Path(m.__file__) for m in (job,motor,check,check.audit,learn,learn.skill)}
    prior = learn.warm()
    cpu = 0.
    rows = []
    for slot in range(2):
        panel = {}
        release,physics = job.SETTINGS[slot]
        for role in ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            data,score = check.audit.load(path)
            assert data['role']==role and data['condition']==[physics,2]
            np.testing.assert_array_equal(release,data['release'])
            cpu += data['cpu']
            if role=='frozen':
                ref = data
            assert all(ref[k]==data[k] for k in ('case','condition','profile_sha256','rig','release'))
            t = check.audit.inputs(ref,data)
            r = data['record']
            m = learn.start(role,prior) if role!='hold' else None
            step = motor.Deferred(motor.study.build('online',None,None)).step
            for j,((x,q,*_),u) in enumerate(zip(r['history'],r['tape']['actions'],strict=True)):
                if m is not None and not j%2:
                    x,_ = m.observe(x)
                command = step(x,np.asarray(q)) if m is not None else np.zeros(5)
                np.testing.assert_array_equal(command,u[:5])
            stats = check.inspect(data,score,motor.study.snapshot.restore().stride)
            stats.update(first_change=t if t<min(len(r['history']),len(ref['record']['history'])) else None,
                         end_n=m.model.n if m is not None else None)
            panel[role] = stats
            print(slot,role,stats['flights'],stats['first_change'],stats['peak'],stats['end_n'])
        rows.append(panel)
    def gain(role):
        return [r['frozen']['flights']-r[role]['flights'] for r in rows]
    passed = min(gain('raw')+gain('hold'))>0 and sum(gain('cold'))>0
    learned = max(gain('online'))<0
    result = dict(rows=rows,passed=passed,learned=learned,cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):learn.digest(f) for f in files})
    print(passed,learned,cpu)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()

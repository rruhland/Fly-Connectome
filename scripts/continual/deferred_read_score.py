"""CL494. Delay every delivered camera packet by one tick, verify native equivalence."""
from pathlib import Path
import json
import numpy as np
from . import deferred_read as job, six_seconds_score as check
from .deferred_read import study, ROOT, ROLES


def report():
    files = {Path(m.__file__) for m in (job,check,check.audit,job.fallback)}
    stride = study.snapshot.restore().stride
    rows = []
    cpu = 0.
    for slot in range(2):
        row = {}
        for role in ROLES:
            paths = [root/f'{role}-{slot}.json.gz' for root in (ROOT,study.ROOT,job.fallback.ROOT)]
            files.update(paths)
            (d,score),(old,expected),(other,_) = map(check.audit.load,paths)
            assert d['role']==role and all(d[k]==old[k]==other[k] for k in (
                   'role','case','release','profile_sha256','rig'))
            assert d['condition'][0]==old['condition'][0]==other['condition'][0]
            assert d['condition'][1]==2 and old['condition'][1]==1
            cpu += d['cpu']
            a,b = d['record'],old['record']
            assert a['capture_sha256']==b['capture_sha256'] and a['views']==b['views']
            assert a['tape']==b['tape'] and score==expected
            packets = [z[0] for z in a['history']]
            assert packets==[None]+[z[0] for z in b['history'][:-1]]
            motor = job.Deferred(study.build(role,None,None))
            for t,((x,q,*_),u) in enumerate(zip(a['history'],a['tape']['actions'],strict=True)):
                assert q==b['history'][t][1]
                np.testing.assert_array_equal(motor.step(None if x is None else np.array(x),np.array(q)),u[:5])
            result = check.inspect(d,score,stride)
            timing = np.array([s[3] for s in a['history'][::2]])/1.e6
            result.update(first_read=a['stats']['first_read'],packets=sum(p is not None for p in packets),
                          peak_motor_ms=float(timing.max()),fallback=other['record']['stats']['credited'])
            row[role] = result
            print(slot,role,result['flights'],result['fallback'],result['ticks'],result['packets'],
                  result['motor_p99'],result['peak_motor_ms'])
        rows.append(row)
    # Latest possible image arrives at 16.667 + 35 ms. Registration is ready
    # by 33.333 + 10 ms. Use one image worker with no overlapping frame jobs.
    margin = (4/60*1000)-(1000/60+35+2.25+.5)
    passed = all(r['online']['flights']>r['online']['fallback'] for r in rows)
    out = dict(rows=rows,passed=passed,vision_margin_ms=margin,cpu=cpu,
               pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,margin,cpu)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()

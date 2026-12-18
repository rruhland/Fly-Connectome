"""CL564. Reissue the six pilot records and verify early changes."""
from pathlib import Path
from time import process_time
import json
from . import quick_response as run
from .quick_response import ROOT,ROLES,prior,study,job
from .roll_memory_score import margin,readings,grader,check,compare


def report():
    start = process_time()
    results = prior.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',results,prior.source.FIT}
    files.update(Path(m.__file__) for m in (run,prior,prior.source,job,study,margin,grader,grader.verify,
                 check,check.audit,compare,study.snapshot))
    base = json.loads(results.read_text())
    rows = []
    cpu = 0.
    for i in (0,3):
        row = dict(base['rows'][i],case=i)
        still = prior.ROOT/f'hold-{i}.json.gz'
        ref = prior.ROOT/f'online-{i}.json.gz'
        files.update([ref,still])
        reference = check.audit.load(ref)[0]
        hold = check.audit.load(still)[0]
        assert row['online']['flights']==reference['record']['stats']['credited']
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role
            cpu += d['cpu']
            assert all(reference[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
            check.audit.inputs(reference,d)
            memory = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                memory.append(step.__self__.changed)
                return step
            v = grader.diagnostic(d,score,role,capture)
            v.update(grader.verify.contrast(d,reference))
            changes = memory[0]
            assert v['action']==(changes[0][0] if changes else None)
            v.update(first_change=changes[0][1] if changes else None,changes=len(changes))
            a,b = readings(d),readings(hold)
            n = min(len(a),len(b))
            if v['before_contact']:
                v['timing'] = margin.timing(a[:n],b[:n],job.clock(v['motion']),int(v['first_contact_s']*1e9))
            row[role] = v
            print(i,role,v['action'],v['first_change'],v['flights'],v['seconds'],v['reason'])
        rows.append(row)
    total = {role:sum(r[role]['flights'] for r in rows) for role in (*ROLES,*prior.ROLES)}
    passed = all(v['adapt']['first_change'] and v['adapt']['first_change']<=5 and
                 v['adapt']['flights']>=v['online']['flights'] for v in rows)
    passed = passed and total['adapt']>max(total[k] for k in ('online','last','reverse'))
    result = dict(rows=rows,total=total,passed=passed,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(total,passed,result['cpu'])
    (ROOT/'pilot.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

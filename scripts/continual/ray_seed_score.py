"""CL568. Separate first-bearing and two-position motion from scale timing."""
from pathlib import Path
import json
from time import process_time
from . import ray_seed as run, roll_prior_score as effects
from .ray_seed import ROOT,job,study,prior,early,ROLES
from .roll_memory_score import margin,readings,grader,check


def report():
    start = process_time()
    result = early.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',result,prior.source.FIT}
    files.update(Path(m.__file__) for m in (run,prior,prior.source,job,study,margin,grader,grader.verify,
                 check,check.audit,study.snapshot,effects,effects.compare))
    base = json.loads(result.read_text())
    rows = []
    cpu = 0.
    for i in range(4):
        row = dict(base['rows'][i])
        still = prior.ROOT/f'hold-{i}.json.gz'
        ref = prior.ROOT/f'online-{i}.json.gz'
        files.update([ref,still])
        reference = check.audit.load(ref)[0]
        hold = check.audit.load(still)[0]
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role
            cpu += d['cpu']
            assert all(reference[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
            check.audit.inputs(reference,d)
            def capture(k,make,*args):
                return run.transform(d['rig'],d['survey'],k,make,*args)
            v = grader.diagnostic(d,score,role,capture)
            v.update(grader.verify.contrast(d,reference))
            a,b = readings(d),readings(hold)
            n = min(len(a),len(b))
            if v['before_contact']:
                v['timing'] = margin.timing(a[:n],b[:n],job.clock(v['motion']),int(v['first_contact_s']*1e9))
            row[role] = v
            print(i,role,v['motion'],v['action'],v['flights'],v['reason'],v.get('timing'),v['seconds'])
        rows.append(row)
    counts = {k:[sum(r[k]['flights'] for r in rows[i:i+2]) for i in (0,2)]
              for k in ('online','early','frozen','hold',*ROLES)}
    passed = {}
    for k in ROLES:
        timing = all(r[k]['motion'] is not None and r[k]['motion']<r['online']['motion']
                     and (r[k].get('timing',{}).get('lead_ns') or 0)>=20_000_000 for r in rows)
        keep = all(r[k]['first_contact_s'] is not None and
                   r[k]['flights']>r['hold']['flights'] for r in rows)
        keep = keep and all(a>=.90*b for a,b in zip(counts[k],counts['online']))
        passed[k] = dict(timing=timing,retained=keep,passed=timing and keep)
    contrasts = {k:effects.difference(rows,'bearing',k) for k in ('pair','early')}
    result = dict(rows=rows,counts=counts,passed=passed,contrasts=contrasts,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(counts,passed,contrasts,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

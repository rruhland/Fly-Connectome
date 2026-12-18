"""CL555. Verify roll-conditioned control on masked public data."""
from pathlib import Path
import json
import sys
from . import roll_memory as run, split_transfer_score as controls
from .roll_memory import ROOT,job,ROLES,study
from .split_transfer_score import margin,readings,grader,check,compare


def report(cases):
    files = {Path(__file__),ROOT/'PROTOCOL.md',run.FIT}
    files.update(Path(m.__file__) for m in (run,controls,job,study,margin,grader,
                 grader.verify,check,check.audit,compare,study.snapshot))
    cpu = 0.
    rows = []
    for i in cases:
        rig,angle,setting = run.condition(i)
        row = {}
        for role in ('hold',*ROLES[:-1]):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and d['rig']==rig and d['twist']==angle
            assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
            cpu += d['cpu']
            memory = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                if k in ('continue','blind','static'):
                    memory.append(step.__self__.player.bias.history)
                return step
            details = grader.diagnostic(d,score,role,capture)
            details.update(memory=memory[0] if memory else [],angle=d['survey']['visible'])
            if role=='hold':
                still = d
            else:
                if role=='continue':
                    ref = d
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey'))
                check.audit.inputs(ref,d)
                details.update(grader.verify.contrast(d,ref))
                a,b = readings(d),readings(still)
                n = min(len(a),len(b))
                if details['before_contact']:
                    details['timing'] = margin.timing(a[:n],b[:n],job.clock(details['motion']),
                                                       int(details['first_contact_s']*1e9))
            row[role] = details
        if row['static']['action'] is not None:
            assert row['continue']['memory'] and row['static']['action']>row['continue']['memory'][0][0]
        print(i,[(k,r['flights'],r['reason'],r.get('action'),r.get('timing',{}).get('lead_ns')) for k,r in row.items()])
        rows.append(row)
    results = {}
    for method in ('continue','static'):
        pair = [r for i,r in zip(cases,rows) if i in (0,3)]
        passed = all(r[method]['flights']>=3 and r[method]['flights']>r['hold']['flights'] for r in pair)
        passed = passed and sum(r[method]['flights']-r['baseline']['flights'] for r in pair)>0
        out = dict(pilot_passed=passed)
        for k in ROLES:
            if k==method:
                continue
            d = compare.contrast(rows,method,k)
            d['rigs'] = [sum(v for j,v in zip(cases,d['deltas']) if j//2==i) for i in (0,1)]
            del d['halves']
            d['benefit'] = len(rows)==4 and min(d['rigs'])>0 and d['without_best']>0
            out[k] = d
        results[method] = out
    result = dict(cpu=cpu,cases=list(cases),rows=rows,comparisons=results,
              pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(cpu,results)
    name = 'results.json' if len(rows)==4 else 'pilot.json'
    (ROOT/name).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report(range(4) if '--full' in sys.argv else (0,3))

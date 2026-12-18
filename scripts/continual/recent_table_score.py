"""CL545. Recover timing, paired flight counts and chronological advantages."""
from dataclasses import asdict
from pathlib import Path
import json
import sys
from . import recent_table as run, split_transfer_score as controls
from .recent_table import ROOT, job, ROLES, study
from .split_transfer_score import margin, readings, grader, check, compare


def report(cases):
    files = {Path(__file__), ROOT/'fit.json', run.MODEL}
    files.update(Path(m.__file__) for m in (run, controls, job, study, margin, grader,
                 grader.verify, check, check.audit, compare, study.snapshot))
    fit = json.loads((ROOT/'fit.json').read_text())
    assert all(run.source.digest(k)==v for k,v in fit['pins'].items())
    assert fit['rigs']==json.loads(json.dumps(list(map(asdict,run.RIGS))))
    cpu = fit['cpu']
    rows = []
    for i in cases:
        slot = i//2*4+i%2
        row = {}
        for role in ('hold',*ROLES[:-1]):
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and d['rig']==('high','shifted')[i//2]
            assert [d['release'],d['condition']]==json.loads(json.dumps(run.condition(i)))
            cpu += d['cpu']
            details = grader.diagnostic(d,score,role,run.transform)
            if role=='hold':
                still = d
            else:
                if role=='recent':
                    ref = d
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig'))
                check.audit.inputs(ref,d)
                details.update(grader.verify.contrast(d,ref))
                a,b = readings(d),readings(still)
                n = min(len(a),len(b))
                if details['motion'] is not None and details['first_contact_s'] is not None and details['before_contact']:
                    details['timing'] = margin.timing(a[:n],b[:n],job.clock(details['motion']),
                                                       int(details['first_contact_s']*1e9))
            row[role] = details
        print(i,[(k,r['flights'],r.get('action'),r.get('timing',{}).get('lead_ns')) for k,r in row.items()])
        rows.append(row)
    results = {}
    for k in ROLES[1:]:
        d = compare.contrast(rows,'recent',k)
        d['rigs'] = [sum(v for j,v in zip(cases,d['deltas']) if j//2==i) for i in (0,1)]
        del d['halves']
        d['benefit'] = len(rows)==4 and min(d['rigs'])>0 and d['without_best']>0
        results[k] = d
    pair = [v for i,v in zip(cases,rows) if i in (0,3)]
    passed = all(v['recent']['flights']>v['hold']['flights'] for v in pair) and (
           sum(2*v['recent']['flights']-v['older']['flights'] for v in pair)>=0)
    result = dict(cpu=cpu,cases=list(cases),rows=rows,passed=passed,comparisons=results,
              pins={str(f.resolve().relative_to(Path.cwd())):run.source.digest(f) for f in files})
    print(cpu,passed,results)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report(range(4) if '--full' in sys.argv else (0,3))

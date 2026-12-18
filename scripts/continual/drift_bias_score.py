"""CL552. Recover timing, paired flight counts and chronological advantages."""
from dataclasses import asdict
from pathlib import Path
import json
import sys
from . import drift_bias as run, split_transfer_score as controls
from .drift_bias import ROOT, job, ROLES, RIGS
from .wrist_exchange import study
from .split_transfer_score import margin, readings, grader, check, compare


def report(cases):
    files = {Path(__file__), ROOT/'PROTOCOL.md',run.split.DATA}
    files.update(Path(m.__file__) for m in (run, controls, job, study, margin, grader,
                 grader.verify, check, check.audit, compare, study.snapshot))
    cpu = 0.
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
            memory = []
            def capture(k,make,*args):
                step = run.transform(k,make,*args)
                if k in ('carry','reverse'):
                    state = step.__self__.player.drift
                    read = state.read
                    def log(t,deadline,v,axis):
                        old = state.n
                        value = read(t,deadline,v,axis)
                        if state.n>old:
                            memory.append([t,value.tolist()])
                        return value
                    state.read = log
                return step
            details = grader.diagnostic(d,score,role,capture)
            details['memory'] = memory
            if role=='hold':
                still = d
            else:
                if role=='carry':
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
        d = compare.contrast(rows,'carry',k)
        d['rigs'] = [sum(v for j,v in zip(cases,d['deltas']) if j//2==i) for i in (0,1)]
        del d['halves']
        d['benefit'] = len(rows)==4 and min(d['rigs'])>0 and d['without_best']>0
        results[k] = d
    pair = [v for i,v in zip(cases,rows) if i in (0,3)]
    passed = all(v['carry']['flights']>v['hold']['flights']
                 and v['baseline']['action'] is not None for v in pair)
    passed = passed and all(sum(v['carry']['flights']-v[k]['flights'] for v in pair)>0
                            for k in ('baseline','reverse'))
    retain = passed and all(results[k]['benefit'] for k in ('baseline','reverse')) if len(rows)==4 else None
    result = dict(cpu=cpu,cases=list(cases),rigs=list(map(asdict,RIGS)),rows=rows,pilot_passed=passed,
              retained=retain,comparisons=results,
              pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(cpu,passed,results)
    name = 'results.json' if len(rows)==4 else 'pilot.json'
    (ROOT/name).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report(range(4) if '--full' in sys.argv else (0,3))

"""CL594. Rebuild transient forecasts and check that no first contact was changed."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import drift_echo as job
from .drift_echo import ROOT, ROLES, source, prior, learned
from .roll_memory_score import grader,check
from .roll_prior_score import difference

CONTROLS = ('success','frozen')


def evaluate(module,i,role,files):
    path = module.ROOT/f'{role}-{i}.json.gz'
    files.add(path)
    d,s = check.audit.load(path)
    rig,roll,settings = source.condition(i)
    assert (d['role'],d['rig'],d['twist'])==(role,rig,roll)
    assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
    actors = []
    def capture(k,make,*args):
        step = module.transform(d['survey'],k,make,*args)
        p = step.__self__.player
        actors.append((p,p.model.n))
        return step
    grade = grader.diagnostic(d,s,role,capture)
    (p,n), = actors
    assert n>0 and (p.model.n>n)==(role!='frozen') and not p.bias.history
    contacts = [e for e in d['record']['tape']['events'] if e['kind']=='contact']
    offsets = [np.subtract(e['ball'],e['center'])[:2]*1000 for e in contacts[:6]]
    grade.update(initial=n,final=p.model.n,slope=p.slope,
                 radius_mm=[float(np.linalg.norm(v)) for v in offsets])
    if module is not source:
        grade['trace'] = p.echo.trace
        assert p.echo.trace and p.echo.trace[0]['first']>contacts[0]['step']
    return d,grade,contacts[0]


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json',
             source.source.FIT,source.source.split.DATA}
    files.update(Path(m.__file__) for m in (job,source,prior,learned,job.runner,source.source,
                source.source.split,prior.study,prior.study.snapshot,grader,grader.verify,check,check.audit))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in CONTROLS+ROLES:
            module = source if role in CONTROLS else job
            d,v,first = evaluate(module,i,role,files)
            if role=='success':
                ref,impact = d,first
            else:
                assert all(d[k]==ref[k] for k in ('release','condition','survey','rig','case'))
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
            if module is job:
                assert impact==first and (v['action'] is None or v['action']>v['trace'][0]['first'])
                cpu += d['cpu']
            row[role] = v
        rows.append(row)
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in row}
    differences = {k:difference(rows,'online',k) for k in totals if k!='online'}
    diff = differences['success']['deltas']
    passed = (all(c['benefit'] for c in differences.values()) and min(diff[1::2])>0
              and sum(min(0,k) for k in diff[::2])>=-2)
    result = dict(rows=rows,totals=totals,differences=differences,passed=passed,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,differences,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

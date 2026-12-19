"""CL596. Verify the crossed steering and body comparisons on masked records."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import side_retest as job
from .side_retest import ROOT,ROLES,source,panel,learned,prior
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',panel.ROOT/'results.json',job.experiment.ROOT/'results.json',
             source.source.FIT,source.source.split.DATA}
    files.update(Path(m.__file__) for m in (job,panel,job.experiment,source,prior,learned,job.runner,source.source,
                source.source.split,prior.study,prior.study.snapshot,grader,grader.verify,check,check.audit))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in ('success',*ROLES):
            module = source if role=='success' else job
            path = (panel.ROOT if role=='success' else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            rig,roll,settings = panel.condition(i)
            assert (d['role'],d['rig'],d['twist'])==(role,rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
            actors = []
            def capture(k,make,*args):
                step = module.transform(d['survey'],k,make,*args)
                p = step.__self__.player
                actors.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            (p,n), = actors
            assert n>0 and (p.model.n>n)==(role!='static') and not p.bias.history
            events = [e for e in d['record']['tape']['events'] if e['kind']=='contact']
            v.update(initial=n,final=p.model.n,effect=p.effect.ravel().tolist(),
                     radius_mm=[float(np.linalg.norm(np.subtract(e['ball'],e['center'])[:2])*1000)
                                for e in events[:6]])
            if role=='success':
                ref,first = d,events[0]
            else:
                cpu += d['cpu']
                assert all(d[k]==ref[k] for k in ('survey','condition','release','case','rig'))
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                if role in ('half','static'):
                    assert events[0]==first and p.echo.trace
                    assert all(w['applied']==.5 for w in p.echo.trace)
                    if role=='half':
                        half = d
                    else:
                        check.audit.inputs(half,d)
                        v['body'] = grader.verify.contrast(d,half)
            row[role] = v
        rows.append(row)
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in row}
    contrasts = {}
    for a,b in [('half','success'),('half','static'),('faults','success'),('static','success')]:
        v = difference(rows,a,b)
        contrasts[a+'-'+b] = dict(v,passed=v['benefit'] and min(v['deltas'])>=-2)
    result = dict(rows=rows,totals=totals,contrasts=contrasts,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,contrasts,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

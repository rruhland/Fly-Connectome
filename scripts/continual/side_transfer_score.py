"""CL598. Validate changed optics and matched stronger steering."""
import json
from pathlib import Path
from time import process_time
from . import side_transfer as job
from .side_transfer import ROOT,ROLES,learned,runner,prior
from .gravity_axis import source
from .roll_memory_score import grader,check,readings,margin
from .roll_prior_score import difference


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.job,job.experiment,job.source,job.views,learned,runner,
                  prior,source,source.split,prior.study,grader,grader.verify,check,check.audit,
                  prior.study.snapshot,margin,source.job,prior.study.interface))
    rows = []
    cpu = 0.
    for i in range(4):
        row = {}
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = job.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            cpu += d['cpu']
            actors = []
            def capture(k,make,*args):
                step = job.transform(d['survey'],k,make,*args)
                if k!='aligned':
                    p = step.__self__.player
                    actors.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                check.audit.inputs(aligned,d)
                if role=='half':
                    ref = d
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                (p,n), = actors
                assert (n==0)==(role=='empty') and (p.model.n>n)==(role!='static')
                assert not p.bias.history
                v.update(initial=n,final=p.model.n)
                if role!='success':
                    assert p.echo.trace and all(w['applied']==.5 for w in p.echo.trace)
                    assert p.slope==p.effect[0,0]
                    v.update(slope=p.slope)
                if v['before_contact']:
                    a,b = readings(d),readings(aligned)
                    limit = min(len(a),len(b))
                    contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                    v['timing'] = margin.timing(a[:limit],b[:limit],source.job.clock(v['motion']),int(contact*1e9))
            row[role] = v
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    differences = {k:difference(rows,'half',k) for k in totals if k!='half'}
    for k,c in differences.items():
        c['passed'] = c['benefit'] and min(c['deltas'])>=-2
        c['seconds'] = [r['half']['seconds']-r[k]['seconds'] for r in rows]
    passed = differences['aligned']['gains']==4 and differences['success']['passed']
    result = dict(rows=rows,totals=totals,differences=differences,passed=passed,
                  cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,differences,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

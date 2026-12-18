"""CL588. Verify the isolated drive and compare against matched CL580 controls."""
import json
from pathlib import Path
from time import process_time
from . import gravity_axis as job, passive_start_score as previous
from .gravity_axis import ROOT,ROLES,reference,source,prior
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA,reference.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,reference,job.runner,job.base,previous,prior,source,
                  source.split,prior.study,grader,grader.verify,check,check.audit,
                  prior.study.snapshot,previous.effects,previous.effects.compare))
    rows = []
    cpu = 0.
    controls = ('aligned','fixed','delayed')
    for i in range(4):
        row = {}
        for role in controls+ROLES:
            module = reference if role in controls else job
            path = module.ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            rig,roll,condition = reference.condition(i)
            assert (d['rig'],d['twist'])==(rig,roll)
            assert [d['release'],d['condition']]==json.loads(json.dumps(condition))
            if module is job:
                cpu += d['cpu']
            actors = []
            def capture(k,make,*args):
                step = module.transform(d['survey'],k,make,*args)
                if k!='aligned':
                    p = step.__self__.motor.__self__.player
                    actors.append((p,p.model.n))
                return step
            v = grader.diagnostic(d,s,role,capture)
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                assert previous.first(d)==previous.first(aligned)
                first = check.audit.inputs(aligned,d)
                assert first>previous.first(d)['step']
                (p,n), = actors
                assert (n==0)==(role=='empty') and (p.model.n>n)==(role!='frozen')
                assert not p.bias.history
                v.update(common=first,initial=n,final=p.model.n)
                if module is job:
                    if role=='success':
                        ref = d
                    check.audit.inputs(ref,d)
                    v.update(grader.verify.contrast(d,ref),slope=p.slope)
                    assert p.effect[0,0]==p.slope
            row[role] = v
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
        rows.append(row)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES+controls}
    differences = {k:difference(rows,'success',k) for k in totals if k!='success'}
    passed = (totals['success']>=.8*totals['delayed'] and differences['aligned']['gains']==4
              and all(differences[k]['benefit'] for k in ('empty','shuffled')))
    result = dict(rows=rows,totals=totals,differences=differences,passed=passed,
                  cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,differences,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

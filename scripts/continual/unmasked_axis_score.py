"""CL591. Verify first contact without requiring an identical passive impact."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import unmasked_axis as job
from .unmasked_axis import ROOT,ROLES,learned,source,runner,prior,reference
from .roll_memory_score import grader,check,readings,margin
from .roll_prior_score import difference


def report():
    from . import achieved_drop as base
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.assisted,reference,reference.drive,learned,runner,
                  prior,source,source.split,prior.study,grader,grader.verify,check,check.audit,
                  prior.study.snapshot,base,base.response,margin,source.job,prior.study.interface))
    with np.load(source.split.DATA) as z:
        factor,_ = base.response.learn(z)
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
                step = job.transform(d['survey'],k,make,base,factor)
                if k not in ('aligned','assisted'):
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
                if role=='success':
                    ref = d
                check.audit.inputs(ref,d)
                v.update(grader.verify.contrast(d,ref))
                if role!='assisted':
                    (p,n), = actors
                    assert (n==0)==(role=='empty') and (p.model.n>n)==(role!='frozen')
                    assert not p.bias.history
                    v.update(initial=n,final=p.model.n)
                    if role!='fixed':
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
    differences = {k:difference(rows,'success',k) for k in totals if k!='success'}
    passed = (all(r['success']['before_contact'] for r in rows) and differences['aligned']['gains']==4
              and totals['success']>=.8*max(totals['fixed'],totals['assisted'])
              and all(differences[k]['benefit'] for k in ('empty','shuffled')))
    result = dict(rows=rows,totals=totals,differences=differences,passed=passed,
                  cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,differences,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

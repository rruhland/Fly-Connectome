"""CL603. Compare causal range recovery, stationary and transferred controllers."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import range_cross as job
from .range_cross import ROOT,ROLES,panel
from .unmasked_axis import learned,source,runner,prior,reference
from .roll_memory_score import grader,check,readings,margin
from .roll_prior_score import difference


def report():
    from . import achieved_drop as base
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT,source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.start,panel,panel.job,panel.job.source,panel.job.source.assisted,reference,reference.drive,learned,runner,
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
            z = d['range_trace']
            assert [w['mode'] for w in z]==d['record']['views'][1:len(z)+1]
            v['missing'] = [w['tick'] for w in z if w['tick'] and not (w['left'] and w['right'])]
            v['rejected'] = [w['tick'] for w in z if w['outer'] and w['left'] and w['right'] and w['mode']=='outside']
            v['changes'] = [w['tick'] for w in z if w['change_mm']]
            if role=='aligned':
                aligned = d
                assert v['motion'] is None
            else:
                assert all(aligned[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                if role=='raw':
                    raw = d
                    assert not v['changes']
                else:
                    check.audit.inputs(aligned,d)
                    if role=='half':
                        ref = d
                        row['raw'].update(grader.verify.contrast(raw,d))
                    check.audit.inputs(ref,d)
                    v.update(grader.verify.contrast(d,ref))
                if role!='assisted':
                    (p,n), = actors
                    assert (n==0)==(role=='empty') and (p.model.n>n)==(role!='static')
                    assert not p.bias.history and p.slope==p.effect[0,0]
                    v.update(initial=n,final=p.model.n)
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
    for v in differences.values():
        v['passed'] = v['benefit'] and min(v['deltas'])>=-2
    recovered = differences['raw']['passed'] and sum(r['half']['flights']>=3 for r in rows)>=3
    motor = differences['aligned']['gains']==4 and totals['half']>=.8*totals['assisted']
    result = dict(rows=rows,totals=totals,differences=differences,recovered=recovered,motor=motor,
                  cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(totals,differences,recovered,motor,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

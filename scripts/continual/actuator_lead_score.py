"""CL610. Audit active compensation separately from same-input prediction."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import actuator_lead as job
from .actuator_lead import ROOT,ROLES,trial,start,bus
from .roll_memory_score import grader,check
from .roll_prior_score import difference


def estimates(data):
    output = {}
    history = data['record']['history']
    step = trial.transform(data['survey'],'half',grader.study.build,None,None)
    stride = step.__self__.limits[0,:5]
    actions = data['record']['tape']['actions']
    for role in ROLES:
        aid = job.Adapter(role)
        sent = np.asarray(history[0][1])
        errors = []
        for i in range(0,len(history),2):
            q = bus.pulses.sensor.encoder(np.array(history[max(0,i-1)][1]))
            aid.observe(q)
            ref = sent
            sent = bus.pulses.sensor.encoder(ref+np.array(actions[i][:5])*stride)
            if i:
                aid.register(ref,sent)
                errors.append(sent)
            if i>=4:
                output.setdefault('follower',[])
                if role==ROLES[0]:
                    output['follower'].append(float(np.abs(q-errors[-2]).mean()))
        output[role] = aid.error
    return {k:dict(early=float(np.mean(v[:12])),all=float(np.mean(v)),n=len(v)) for k,v in output.items()}


def report():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'results.json',job.DATA,job.FIT}
    files.update(Path(v.__file__) for v in (job,trial,bus,start,job.prior,job.response,
                 grader,grader.verify,check,check.audit))
    rows,diagnostics = [],[]
    cpu = 0.
    for i in range(4):
        row = {}
        for role in ('half',*ROLES):
            path = (trial.ROOT if role=='half' else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            create = job.Adapter
            actors = []
            def build(k):
                a = create(k)
                actors.append((a,a.memory.n))
                return a
            def capture(k,make,*args):
                return (trial if k=='half' else job).transform(d['survey'],k,make,*args)
            with patch.object(job,'Adapter',build):
                v = grader.diagnostic(d,s,role,capture)
            if role=='half':
                diagnostics.append(estimates(d))
                original = d
            else:
                cpu += d['cpu']
                assert all(original[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                check.audit.inputs(original,d)
                v.update(grader.verify.contrast(d,original))
                (a,n), = actors
                assert v['action']==next(iter(a.changed),None)
                assert (n>0)==(role in ('online','frozen'))
                assert (a.memory.n>n)==(role in ('online','cold'))
                v.update(modified=len(a.changed),initial=n,final=a.memory.n)
                if role=='online':
                    ref = d
                check.audit.inputs(ref,d)
                v['vs_online'] = grader.verify.contrast(d,ref)
            row[role] = v
        rows.append(row)
        print(i,[(k,v['flights'],v.get('action'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
    totals = {k:sum(r[k]['flights'] for r in rows) for k in rows[0]}
    tests = {k:difference(rows,'online',k) for k in totals if k!='online'}
    passed = all(v['benefit'] and min(v['deltas'])>=-2 for v in tests.values())
    result = dict(rows=rows,totals=totals,predictions=diagnostics,tests=tests,passed=passed,
                  cpu=cpu+process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):start.base.digest(f) for f in files})
    print(totals,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

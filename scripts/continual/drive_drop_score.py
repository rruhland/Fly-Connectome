"""CL627. Audit issued commands, first motion, transfer and continued adaptation."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import drive_drop as job
from .drive_drop import ROOT,ROLES,worker,digest,trial,table
from .roll_memory_score import grader,check,margin,readings
from .roll_prior_score import difference
from .wrist_exchange import clock


def summarize(rows):
    totals = {k:sum(r[k]['flights'] for r in rows) for k in rows[0]}
    comps = {k:difference(rows,'online',k) for k in totals if k!='online'}
    early = {k:float(np.mean([r[k]['error'] for r in rows])) for k in ROLES}
    def better(k):
        c = comps[k]
        return c['benefit'] and min(c['deltas'])>=-2
    transfer = all(better(k) and early['online']<early[k] for k in ('unchanged','cold'))
    return dict(totals=totals,comparisons=comps,early=early,transfer=transfer,
                updates=better('frozen'),passed=transfer and better('frozen'))


def audit(harness):
    trace = harness.trace
    start = next(i for i,r in enumerate(trace) if any(r['desired']))
    section = trace[start:start+12]
    errors = [np.abs(np.subtract(r['real'],r['desired'])) for r in section]
    assert len(section)==12
    assert all(max(abs(x) for k in ('desired','request','real') for x in r[k])<=8 for r in trace)
    assert all(r['real']==job.counts(np.array(r['request']),harness.strength).tolist() for r in trace)
    updates = sum(a['belief']!=b['belief'] for a,b in zip(trace,trace[1:]))
    if harness.adapter.role=='frozen':
        assert not updates
    return dict(error=float(np.mean(errors)),first_error=float(np.mean(errors[0])),
                updates=updates,first=section[0],last=section[-1],prefix=trace[:start+1])


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'results.json',table.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,trial,table,grader,grader.verify,check,check.audit,
         margin,grader.study,grader.study.interface,grader.study.snapshot,grader.compare))
    source = worker._read(table.ROOT/'results.json')
    cpu = 0.
    rows = []
    for i in range(4):
        prior,links = job.lesson(i)
        files.update(links)
        lesson, = [r for r in source['lessons'] if r['index']==3 and r['slot']==i]
        np.testing.assert_array_equal(job.GRID[prior.argmax(0)],lesson['stored'])
        np.testing.assert_array_equal(lesson['gains'],table.profiles(i)[3])
        row = {}
        for role in ('aligned','half',*ROLES):
            path = (ROOT if role in ROLES else trial.ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert d['role']==role
            if role=='aligned':
                still = d
            else:
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                check.audit.inputs(still,d)
            if role=='half':
                ref = d
            if role not in ROLES:
                row[role] = dict(flights=s[0],first_contact_s=next(
                    e['time'] for e in d['record']['tape']['events'] if e['kind']=='contact'))
                continue
            cpu += d['cpu']
            check.audit.inputs(ref,d)
            actors = []
            def capture(k,make,*args):
                obj = job.transform(i,d['survey'],k,make,*args)
                actors.append(obj)
                return obj
            v = grader.diagnostic(d,s,role,capture)
            actor, = actors
            metrics = audit(actor)
            prefix = metrics.pop('prefix')
            if role=='online':
                live = d
                original = [r['desired'] for r in prefix]
            else:
                assert [r['desired'] for r in prefix]==original
            check.audit.inputs(live,d)
            v.update(adapter=metrics,table_lesson=lesson['id'],won=lesson['legal'],error=metrics['error'],
                     vs_online=grader.verify.contrast(d,live))
            if v['before_contact']:
                a,b = readings(d),readings(still)
                n = min(len(a),len(b))
                deadline = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:n],b[:n],clock(v['motion']),int(deadline*1.e9))
            row[role] = v
        print(i,[(role,r['flights'],round(r.get('error',0.),3)) for role,r in row.items()],flush=True)
        rows.append(row)
    result = summarize(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,cpu=cpu+process_time()-begin,**result,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

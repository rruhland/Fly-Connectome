"""CL628. Audit common histories, masked commands and first-drop results."""
import json
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import drop_feedback as job, drive_drop_score as previous
from .drop_feedback import ROOT,ROLES,worker,digest
from .drive_drop_score import grader,check,margin,readings,difference,clock


def summarize(rows):
    assert len(rows)==4
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    comps = {k:difference(rows,'adapt',k) for k in ('aligned','fixed','scramble')}
    comps['ordinary'] = difference(rows,'ordinary_adapt','ordinary')
    early = {k:float(np.mean([r[k]['error'] for r in rows])) for k in ROLES[1:]}
    adapt = all(comps[k]['benefit'] and min(comps[k]['deltas'])>=-2 and early['adapt']<early[k]
                for k in ('fixed','scramble'))
    ordinary = min(comps['ordinary']['rigs'])>=0 and min(comps['ordinary']['deltas'])>=-2
    return dict(totals=totals,comparisons=comps,early=early,changed=adapt,retained=ordinary,
                passed=adapt and ordinary)


def first_delta(left,right):
    return next((v['t'] for v,w in zip(left,right) if v['request']!=w['request']),None)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.prior.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,job.prior,previous,grader,grader.verify,check,check.audit,
         margin,grader.study,grader.study.interface,grader.study.snapshot,grader.compare))
    rows = []
    cpu = 0.
    for i in range(4):
        rig,angle,setting = job.condition(i)
        row,records,traces = {},{},{}
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            assert (d['role'],d['rig'],d['twist'])==(role,rig,angle)
            assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
            if role=='aligned':
                still = d
            else:
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
                check.audit.inputs(still,d)
            cpu += d['cpu']
            actors = []
            def capture(k,make,*args):
                obj = job.transform(i,d['survey'],k,make,*args)
                actors.append(obj)
                return obj
            v = grader.diagnostic(d,s,role,capture)
            records[role] = d
            row[role] = v
            if role=='aligned':
                assert v['motion'] is None
                continue
            actor, = actors
            metrics = previous.audit(actor)
            prefix = metrics.pop('prefix')
            traces[role] = actor.trace
            if role=='adapt':
                original = [r['desired'] for r in prefix]
            assert [r['desired'] for r in prefix]==[r['request'] for r in prefix]==original
            v.update(adapter=metrics,error=metrics['error'])
            if v['before_contact']:
                a,b = readings(d),readings(still)
                n = min(len(a),len(b))
                deadline = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:n],b[:n],clock(v['motion']),int(deadline*1.e9))
        for k,control in [('adapt','fixed'),('scramble','fixed'),('ordinary_adapt','ordinary')]:
            check.audit.inputs(records[control],records[k])
            first = first_delta(traces[k],traces[control])
            first_effect = grader.verify.contrast(records[k],records[control])
            if first_effect['action'] is not None and first_effect['action']<min(
                    len(records[a]['record']['history']) for a in (k,control)):
                assert first is not None and first<=first_effect['action']
            row[k].update(first_request=first,vs_control=first_effect)
        print(i,[(k,v['flights'],round(v.get('error',0.),3)) for k,v in row.items()],flush=True)
        rows.append(row)
    result = summarize(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,cpu=cpu+process_time()-begin,**result,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

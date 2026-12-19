"""CL606. Reissue on delayed imagery and compare motion to passive encoder traces."""
from pathlib import Path
from time import process_time
import json
from . import late_range as job,range_memory_score as audit
from .late_range import ROOT,ROLES,start,panel,trial
from .roll_memory_score import grader,check,readings,margin
from .roll_prior_score import difference


def report():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,audit,trial,start,panel,start.wrist,grader,grader.verify,
                                           check,check.audit,margin,panel.job,panel.job.job))
    cpu = 0.
    rows = []
    for i in range(4):
        path = trial.ROOT/f'aligned-{i}.json.gz'
        files.add(path)
        fixed,s = check.audit.load(path)
        stationary = audit.grade(fixed,s,'aligned',trial.transform)
        row = {}
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,s = check.audit.load(path)
            cpu += d['cpu']
            assert d['role']==role and d['record']['views'][1]=='missing'
            assert all(fixed[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey','twist'))
            assert d['record']['history'][6][0] is None
            v = audit.grade(d,s,role,job.transform)
            if role=='raw':
                ref = d
            v.update(grader.verify.contrast(d,ref))
            if v['before_contact']:
                a,b = readings(d),readings(fixed)
                n = min(len(a),len(b))
                until = min(v['first_contact_s'],stationary['first_contact_s'])
                v['timing'] = margin.timing(a[:n],b[:n],start.wrist.clock(v['motion']),int(until*1.e9))
            row[role] = v
        print(i,[(k,v['flights'],v['motion'],v.get('timing',{}).get('lead_ns'),round(v['seconds'],2)) for k,v in row.items()],flush=True)
        rows.append(row)
    results = {}
    for role,control in (('project','raw'),('moving','raw'),('moving','project')):
        stats = difference(rows,role,control)
        stats['passed'] = stats['benefit'] and min(stats['deltas'])>=-2 and sum(r[role]['flights']>=3 for r in rows)>=3
        results[role+'-'+control] = stats
    totals = {k:sum(r[k]['flights'] for r in rows) for k in ROLES}
    measured = {k:sum(r[k].get('timing',{}).get('detected',False) for r in rows) for k in ROLES}
    result = dict(rows=rows,totals=totals,measured=measured,differences=results,cpu=cpu+process_time()-begin,
                  pins={str(f.resolve().relative_to(Path.cwd())):start.base.digest(f) for f in files})
    print(totals,measured,results,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

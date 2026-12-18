"""CL560. Replay online updates, test behavioral replication on each rig."""
from pathlib import Path
import json
from time import process_time
from . import body_retest as run, roll_prior_score as controls
from .body_retest import ROOT,ROLES,study,job,source
from .roll_memory_score import margin,readings,grader,check,compare


def verdict(rows,other):
    d = controls.difference(rows,'online',other)
    d['contact_losses'] = sum(r[other]['first_contact_s'] is not None and
                              r['online']['first_contact_s'] is None for r in rows)
    d['replicated'] = d['benefit'] and not d['contact_losses']
    return d


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT}
    files.update(Path(m.__file__) for m in (run,run.fit,source,controls,controls.controls,job,
                 study,margin,grader,grader.verify,check,check.audit,compare,study.snapshot))
    rows = []
    cpu = 0.
    for i in range(4):
        rig,angle,setting = run.condition(i)
        row = {}
        for role in ('hold',*ROLES[:-1]):
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and d['rig']==rig and d['twist']==angle
            assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
            cpu += d['cpu']
            players = []
            def capture(k,make,*args):
                step = run.transform(d['survey'],k,make,*args)
                if k!='hold':
                    p = step.__self__.player
                    players.append((p,p.model.n))
                return step
            details = grader.diagnostic(d,score,role,capture)
            if role=='hold':
                still = d
            else:
                p,n = players[0]
                assert (n==0)==(role=='cold') and not p.bias.history
                assert (p.model.n>n)==(role!='frozen')
                if role=='online':
                    ref = d
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey'))
                check.audit.inputs(ref,d)
                details.update(grader.verify.contrast(d,ref))
                details.update(initial=n,final=p.model.n)
                a,b = readings(d),readings(still)
                count = min(len(a),len(b))
                if details['before_contact']:
                    details['timing'] = margin.timing(a[:count],b[:count],job.clock(details['motion']),
                                                     int(details['first_contact_s']*1e9))
            row[role] = details
        print(i,[(k,r['flights'],r.get('action'),r.get('timing',{}).get('lead_ns')) for k,r in row.items()])
        rows.append(row)
    results = {k:verdict(rows,k) for k in ROLES[1:]}
    cpu += process_time()-start
    result = dict(cpu=cpu,rows=rows,comparisons=results,
              pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(cpu,results)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

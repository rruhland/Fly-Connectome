"""CL558. Compare crossed component swaps and verify public control."""
from pathlib import Path
import json
from time import process_time
from . import roll_prior as run, roll_memory_score as controls
from .roll_prior import ROOT,ROLES,study,job,source
from .roll_memory_score import margin,readings,grader,check,compare


def difference(rows,left,right):
    d = compare.contrast(rows,left,right)
    d['rigs'] = [sum(d['deltas'][:2]),sum(d['deltas'][2:])]
    del d['halves']
    d['benefit'] = min(d['rigs'])>0 and d['without_best']>0
    return d


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.FIT}
    files.update(Path(m.__file__) for m in (run,source,controls,job,study,margin,grader,
                 grader.verify,check,check.audit,compare,study.snapshot))
    cpu = 0.
    rows = []
    for i in range(4):
        rig,angle,setting = source.condition(i)
        row = {}
        for role in ('hold','continue','static',*ROLES):
            module = run if role in ROLES else source
            path = module.ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and d['rig']==rig and d['twist']==angle
            assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
            if module is run:
                cpu += d['cpu']
            players = []
            def capture(k,make,*args):
                step = module.transform(d['survey'],k,make,*args)
                if k!='hold':
                    p = step.__self__.player
                    players.append((p,p.model.n))
                return step
            details = grader.diagnostic(d,score,role,capture)
            if role=='hold':
                still = d
            else:
                p,n = players[0]
                assert (n==0)==(role in ('cold','both'))
                assert (p.model.n>n)==(role!='frozen')
                if role=='continue':
                    ref = d
                if role=='static':
                    static = d
                assert all(still[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','survey'))
                check.audit.inputs(ref,d)
                details.update(grader.verify.contrast(d,ref))
                details.update(writes=len(p.bias.history),initial=n,final=p.model.n)
                if role=='frozen':
                    check.audit.inputs(static,d)
                    details['against_static'] = grader.verify.contrast(d,static)
                a,b = readings(d),readings(still)
                count = min(len(a),len(b))
                if details['before_contact']:
                    details['timing'] = margin.timing(a[:count],b[:count],job.clock(details['motion']),
                                                     int(details['first_contact_s']*1e9))
            row[role] = details
        print(i,[(k,r['flights'],r.get('action'),r.get('timing',{}).get('lead_ns')) for k,r in row.items()])
        rows.append(row)
    results = {left+'-'+right:difference(rows,left,right) for left,right in (
        ('continue','cold'),('simple','both'),('continue','simple'),('cold','both'),
        ('continue','frozen'),('static','frozen'),('continue','static'),('continue','hold'))}
    cpu += process_time()-start
    result = dict(cpu=cpu,rows=rows,comparisons=results,
              pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(cpu,results)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

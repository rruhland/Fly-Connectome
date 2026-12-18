"""CL593. Reissue both controllers with both damping values for each launch."""
from pathlib import Path
from time import process_time
import json
from . import damping_cross as cross
from .damping_cross import ROOT, ROLES, source, prior, runner, learned
from .roll_memory_score import grader, check


def evaluate(path,module,i,role,files):
    files.add(path)
    d,s = check.audit.load(path)
    rig,roll,settings = module.condition(i)
    assert (d['role'],d['rig'],d['twist'])==(role,rig,roll)
    assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
    actors = []
    def capture(k,make,*args):
        step = source.transform(d['survey'],k,make,*args)
        p = step.__self__.player
        actors.append((p,p.model.n))
        return step
    grade = grader.diagnostic(d,s,role,capture)
    (p,n), = actors
    assert (n==0)==(role=='empty') and p.model.n>n and not p.bias.history
    grade.update(initial=n,final=p.model.n,slope=p.slope,
                 heights=[e['rise'] for e in d['record']['tape']['events'] if e['kind']=='bounce'])
    return d,grade


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json',
             source.source.FIT,source.source.split.DATA}
    files.update(Path(m.__file__) for m in (cross,source,prior,learned,runner,source.source,
                source.source.split,prior.study,prior.study.snapshot,grader,grader.verify,check,check.audit))
    rows = []
    cpu = 0.
    for i in range(4):
        row = dict(index=i,rig=source.condition(i)[0],survey_equal=True)
        ref = {}
        for role in ROLES:
            records = []
            for name,module in [('original',source),('swap',cross)]:
                path = module.ROOT/f'{role}-{i}.json.gz'
                d,v = evaluate(path,module,i,role,files)
                if module is cross:
                    cpu += d['cpu']
                group = row.setdefault(name,dict(damping=d['condition'][0]['damping']))
                if role=='success':
                    ref[name] = d
                check.audit.inputs(ref[name],d)
                group[role] = v
                records.append(d)
            a,b = records
            assert all(a[k]==b[k] for k in ('release','case','rig','profile_sha256','twist'))
            row['survey_equal'] &= a['survey']==b['survey']
            cfg,lag = a['condition']
            assert b['condition']==[dict(cfg,damping=row['swap']['damping']),lag]
            assert row['original']['damping']!=row['swap']['damping']
            row[role+'_first_difference'] = grader.verify.contrast(a,b)
        for name in ('original','swap'):
            g = row[name]
            g['gain'] = g['success']['flights']-g['empty']['flights']
            print(i,name,g['damping'],[(k,g[k]['flights'],g[k]['seconds']) for k in ROLES],g['gain'],
                  row['survey_equal'],row['success_first_difference'],flush=True)
        rows.append(row)
    before,now = [[r[k]['gain'] for r in rows] for k in ('original','swap')]
    assert before==[6,-1,8,-1]
    products = [x*y for x,y in zip(before,now)]
    verdict = 'damping' if max(products)<0 else 'launch_and_mount' if min(products)>0 else 'inconclusive'
    result = dict(rows=rows,original=before,swap=now,verdict=verdict,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.study.snapshot.digest(f) for f in files})
    print(verdict,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

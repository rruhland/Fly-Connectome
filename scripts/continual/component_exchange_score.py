"""CL548. Check matched controls and main effects on both rigs."""
from pathlib import Path
import json
from . import component_exchange as job, recent_table_score as parent
from .component_exchange import study, ROOT
from .recent_table_score import check, grader, compare


def contrast(rows,a,b):
    d = compare.contrast(rows,a,b)
    d['rigs'] = [sum(d['deltas'][:2]),sum(d['deltas'][2:])]
    del d['halves']
    return d


def report():
    files = {Path(__file__),Path(job.__file__),Path(parent.__file__),Path(study.__file__),
             Path(grader.__file__),Path(check.__file__),Path(check.audit.__file__),Path(compare.__file__)}
    cpu = 0.
    rows = []
    for i,slot in enumerate((0,1,4,5)):
        row = {}
        for role in ('recent','older',*job.ROLES):
            module = job if role in job.ROLES else study
            src = module.ROOT/f'{role}-{slot}.json.gz'
            files.add(src)
            data,score = check.audit.load(src)
            assert data['role']==role and [data['release'],data['condition']]==json.loads(json.dumps(study.condition(i)))
            if role=='recent':
                ref = data
            if role=='older':
                old = data
            assert all(ref[k]==data[k] for k in ('case','rig','profile_sha256'))
            check.audit.inputs(ref,data)
            result = grader.diagnostic(data,score,role,module.transform)
            result['recent'] = grader.verify.contrast(data,ref)
            if module is job:
                cpu += data['cpu']
                check.audit.inputs(old,data)
                result['older'] = grader.verify.contrast(data,old)
            row[role] = result
        rows.append(row)
        print(i,[(k,v['flights'],v['recent']['action']) for k,v in row.items()])
    results = {}
    for role,other in (job.ROLES,job.ROLES[::-1]):
        d = [contrast(rows,role,'recent'),contrast(rows,'older',other)]
        reverse = [contrast(rows,'recent',role),contrast(rows,other,'older')]
        def wins(group):
            return all(min(g['rigs'])>0 and g['without_best']>0 for g in group)
        results[role] = dict(comparisons=d,older=wins(d),recent=wins(reverse))
    print(results,cpu)
    out = dict(rows=rows,cpu=cpu,results=results,
            pins={str(f.resolve().relative_to(Path.cwd())):study.source.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

"""CL509. Compare matched online inverse memories on the same eight directions minus handle hits."""
from pathlib import Path
import json
import numpy as np
from . import body_lessons as job, scatter_score as grading
from .body_lessons import ROOT,ROLES,SLOTS,study
from .scatter_score import check,delayed


def compare(rows,a,b):
    x = [row[a]['flights'] for row in rows]
    y = [row[b]['flights'] for row in rows]
    d = np.subtract(x,y)
    halves = d.reshape(2,3).sum(1)
    change = sum(n>=3 for n in x)-sum(n>=3 for n in y)
    rest = int(d.sum()-d.max())
    return dict(deltas=d.tolist(),halves=halves.tolist(),three_change=change,without_best=rest,
                passed=bool(min(halves)>0 and rest>0 and change>=0))


def main():
    models,ids = job.learn()
    files = {Path(m.__file__) for m in (job,job.job,grading,check,check.audit,study,delayed)}
    files.add(Path(__file__))
    stride = study.snapshot.restore().stride
    rows = []
    cpu = 0.
    for slot in SLOTS:
        panel = {}
        for role in ('online','cold',*ROLES):
            folder = ROOT if role in ROLES else job.job.ROOT
            path = folder/f'{role}-{slot}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert role==d['role'] and d['release_index']==slot%4+1
            if role=='online':
                ref = d
            if role in ROLES:
                step = delayed.Deferred(job.build(role)).step
                cpu += d['cpu']
                first = None
                for j,((x,q,*_),u) in enumerate(zip(ref['record']['history'],ref['record']['tape']['actions'],strict=True)):
                    if not np.array_equal(step(x,np.asarray(q)),u[:5]):
                        first = j
                        break
                step = delayed.Deferred(job.build(role)).step
            else:
                step = delayed.Deferred(study.build(role,None,None)).step
            panel[role] = grading.grade(d,score,ref,step,stride)
            if role in ROLES:
                assert first==panel[role]['divergence']
        print(slot,[(k,d['flights'],d['divergence']) for k,d in panel.items()])
        rows.append(panel)
    comparisons = {role:{other:compare(rows,role,other) for other in ('online','cold','win','fault')
                         if other!=role} for role in ROLES}
    keep = [k for k in ROLES if comparisons[k]['cold']['passed']]
    mixed = all(comparisons['mixed'][k]['passed'] for k in ('win','fault','cold'))
    print(keep,mixed,cpu)
    out = dict(rows=rows,training_ids=ids,n={k:m.n for k,m in models.items()},contrasts=comparisons,
        above_cold=keep,mixed=mixed,cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f)
                                                 for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

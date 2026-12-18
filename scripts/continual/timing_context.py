"""CL529. Do timing estimates cross from ordinary movements to assisted and cold ones?"""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import phase_memory_score as prior,clock_controls as controls
from .phase_memory_score import m,study,archive,UNIT

ROOT = Path('artifacts/cl529_timing_context')


def read(data,coeff,stride):
    r = data['record']
    early,late = m.Memory(coeff),m.Memory(coeff)
    ref = np.asarray(r['history'][0][1][:5])
    steps = []
    for t in range(2,len(r['history']),2):
        u = np.array(r['tape']['actions'][t-2][:5])*stride
        ref = ref+u
        q = np.rint(np.array(r['history'][t-1][1][:5])/UNIT)
        for model in (early,late):
            model.issue(u)
            model.observe(q-ref/UNIT,model is late)
        if t>2 and u.any():
            steps.append((t,early.shift,late.shift))
    return dict(tick=steps[1][0],second=steps[1][1:],end=(early.shift,late.shift))


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',archive.TABLE,Path(__file__)}
    files.update(Path(k.__file__) for k in (m,prior,archive,controls,study.snapshot))
    coeff,_ = m.fit(archive.training())
    stride = study.snapshot.restore().stride
    rows = []
    for i in range(8):
        for role in (('diagonal',) if i%4 else ('diagonal','online','frozen','cold','assisted')):
            path = (prior.wrist.prior.job.ROOT/f'online-{i}.json.gz' if role=='diagonal'
                    else controls.ROOT/f'{role}-{i}.json.gz')
            files.add(path)
            data = archive.load(path)
            stats = read(data,coeff,stride)
            rows.append(dict(path=str(path),target=data['condition'][0]['delay_steps']/8,**stats))
            print(i,role,stats['tick'],np.round([stats['second'][0],stats['end'][0]],3))
    target = np.array([r['target'] for r in rows])
    midpoint = 3/16
    passed = True
    summary = {}
    for name in ('second','end'):
        a,b = np.array([r[name] for r in rows]).T
        errors = np.abs([a,b,np.zeros_like(a),np.full_like(a,midpoint)]-target).mean(1)
        hits = [int(((a[m]>midpoint)==(target[m]>midpoint)).sum()) for m in (target==0,target>0)]
        summary[name] = dict(mae=errors.tolist(),correct=hits)
        passed &= bool(errors[0]<min(errors[2:]) and (name=='end' or min(hits)>=7))
    print(summary,passed)
    out = dict(rows=rows,passed=passed,summary=summary,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):study.snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()

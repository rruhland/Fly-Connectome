"""CL563. Predict the next available early encoder, then reveal its error."""
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import exchange_lag as model, phase_memory_score as prior
from .phase_memory_score import archive,study,m
from .exchange_lag import ROOT,UNIT

NAMES = ('tracking','previous','table','last','shift','shared','zero')


def grade(d,coeff,stride):
    r = d['record']
    q = np.rint(np.array([v[1] for v in r['history']])/UNIT)
    u = np.array(r['tape']['actions'])[:,:5]*stride/UNIT
    initial = np.array(r['history'][0][1])/UNIT+u[0]
    np.testing.assert_allclose(initial,q[0],rtol=0,atol=1.e-7)
    assert not u[1::2].any()
    ref = q[0].copy()
    response = model.Response(coeff)
    cold = model.Response(np.zeros_like(coeff))
    shift = m.Memory(coeff)
    last = previous = np.zeros(5)
    moving,idle = [],[]
    for t in range(0,len(q)-2,2):
        step = np.rint(u[t]) if t else np.zeros(5)
        ref += step
        shift.issue(step*UNIT)
        mean,direction = shift.pair(False)
        y = response.issue(step)
        z = cold.issue(step)
        guesses = np.stack([np.zeros(5),previous,mean,mean+last,mean+shift.shift*direction,y,z])
        actual = q[t+1]-ref
        error = abs(guesses-actual).mean(axis=1)
        (moving if step.any() else idle).append(error)
        last,previous = actual-mean,actual
        shift.observe(actual)
        response.observe(actual)
        cold.observe(actual)
    assert len(moving)>5
    return dict(changes=len(moving),idle_count=len(idle),**{k:np.mean(v,axis=0).tolist()
        for k,v in [('idle',idle),('moving',moving),('early',moving[:5]),('late',moving[5:])]})


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',archive.TABLE,study.snapshot.ROOT/'table.npz'}
    files.update(Path(x.__file__) for x in (model,m,prior,archive,study.snapshot))
    coeff,_ = m.fit(archive.training())
    stride = study.snapshot.restore().stride
    rows = []
    for panel,role in (('cl555_roll_memory','static'),('cl560_body_retest','online')):
        for i in range(4):
            path = Path('artifacts')/panel/f'{role}-{i}.json.gz'
            files.add(path)
            d = archive.load(path)
            rows.append(dict(panel=panel[:5],case=i,rig=d['rig'],**grade(d,coeff,stride)))
    summary = {}
    for name in ('all','high','shifted','cl555','cl560'):
        group = [r for r in rows if name in (r['panel'],r['rig'],'all')]
        summary[name] = {k:np.mean([r[k] for r in group],axis=0).tolist() for k in ('idle','moving','early','late')}
        print(name,'moving',np.round(summary[name]['moving'],4),'early',np.round(summary[name]['early'],4))
    a = summary['all']
    passed = all(r['moving'][5]<min(r['moving'][i] for i in (0,2,3)) for r in summary.values())
    passed = passed and a['moving'][5]<a['moving'][4] and a['early'][5]<a['early'][2]
    out = dict(names=NAMES,rows=rows,summary=summary,passed=passed,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()

"""CL528. One 30 Hz sample per command, with other phases hidden from adaptation."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import phase_memory as m, portable_response_score as archive, wrist_exchange as wrist, conditional_drive as delay
from .phase_memory import UNIT,ROOT
from .scatter import study

NAMES = ('hold','instant','table','adaptive','wrong')


def grade(data,coeff,stride):
    r = data['record']
    q = np.rint(np.asarray([row[1][:5] for row in r['history']])/UNIT)
    u = np.asarray(r['tape']['actions'])[:,:5]*stride
    assert not u[1::2].any()
    observers = [m.Memory(coeff) for _ in range(3)]
    early,wrong,regular = observers
    ref = np.asarray(r['history'][0][1][:5])
    errors,changes,pre,shift = [],[],[],[]
    for t in range(2,len(q),2):
        step = u[t-2]
        ref = ref+step
        np.testing.assert_allclose(ref/UNIT,np.rint(ref/UNIT),atol=1.e-7,rtol=0.)
        for obj in observers:
            obj.issue(step)
        initial = q[t-1]-ref/UNIT
        residual = early.observe(initial)
        mismatched = wrong.observe(initial,True)
        predictions = [q[t-1],ref/UNIT,early.predict(ref,False)/UNIT,early.predict(ref)/UNIT,wrong.predict(ref)/UNIT]
        errors.append(abs(np.asarray(predictions)-q[t]).mean(1))
        changes.append(bool(t>2 and step.any()))
        # Independent second observer only ever gets even samples.
        reg = regular.observe(q[t]-ref/UNIT,True)
        pre.append(abs(np.stack((residual,mismatched,reg))).mean(1))
        shift.append([o.shift for o in observers])
    moving = np.asarray(errors)[changes]
    return dict(n=len(errors),moving=len(moving),all=np.mean(errors,0).tolist(),motion=moving.mean(0).tolist(),
                first=moving[:5].mean(0).tolist(),seen=np.mean(pre,0).tolist(),shift=shift[-1],
                first_shift=np.asarray(shift)[changes][:5,-3].tolist())


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',archive.TABLE}
    files.update(Path(k.__file__) for k in (m,archive,wrist,delay,study.snapshot))
    coeff,count = m.fit(archive.training())
    stride = study.snapshot.restore().stride
    rows = []
    for folder,role,slots,rig in ((wrist.ROOT,'online',(0,1),'high'),(wrist.ROOT,'online',(4,5),'shift'),
            (delay.ROOT,'frozen',(0,1),'lag'),(delay.ROOT,'always',(0,1),'lag'),(wrist.prior.ROOT,'frozen',(0,1),'high')):
        for i in slots:
            path = folder/f'{role}-{i}.json.gz'
            files.add(path)
            row = grade(archive.load(path),coeff,stride)
            rows.append(dict(path=str(path),rig=rig,**row))
            print(rig,role,i,np.round(row['all'],4),np.round(row['shift'],3))
    summary = {}
    for name in ('high','shift','lag','changed','all'):
        group = [r for r in rows if name in ('all',r['rig']) or (name=='changed' and r['rig']!='high')]
        summary[name] = {k:np.mean([r[k] for r in group],axis=0).tolist() for k in
                         ('all','motion','first','seen','shift')}
        print(name,np.round(summary[name]['all'],4),np.round(summary[name]['motion'],4))
    passed = bool(all(s['all'][3]<min(s['all'][:2]) for s in summary.values()) and
                  summary['changed']['all'][3]<summary['changed']['all'][2])
    out = dict(passed=passed,names=NAMES,rows=rows,summary=summary,coeff=coeff.tolist(),counts=count,
               cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):study.snapshot.digest(p) for p in files})
    print(passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()

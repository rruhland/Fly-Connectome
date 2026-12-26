"""CL1588. Post hoc intervention on the one preceding update that reversed a choice."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import reply_judge as study
from .reply_judge import ROOT,SOURCE,archive


def intervention(rows,record,origin,target,role,anchored):
    """Change one write, allowing later choices to follow it or holding the prefix."""
    learner = study.train(rows[:12],'online')
    path = []
    for r,observed in zip(rows[12:],record,strict=True):
        if 'leg' not in r:
            path.append(dict(id=r['id'],action=None,score=r['scores'][0]))
            continue
        a,p = learner.choose(r['forecast'])
        at = r['id']
        if at==target:
            target_estimate = dict(action=a,prediction=p)
        elif anchored:
            a = observed['action']
        writes = [a]
        if at==origin:
            assert a==observed['action']
            assert r['scores'][0]==r['scores'][1] and r['paid']==r['next']==[False,False]
            writes = {'observed':[a],'omit':[],'paired':[0,1],'other':[1-a]}[role]
        path.append(dict(id=at,action=a,score=r['scores'][a]))
        for k in writes:
            learner.observe(r['forecast'],k,r['paid'][k],r['next'][k])
        if anchored and at==target:
            return target_estimate
    return dict(target=target_estimate,total=sum(q['score'] for q in path),
                changed=[q['id'] for q,r in zip(path,record,strict=True) if q['action']!=r['action']],
                scores=[q['score'] for q in path])


def run():
    start = process_time()
    data = ROOT/'results.json'
    checks = ROOT/'checks.json'
    original = archive.read(data)['records']['online']
    links = [(i,r['id']) for r in archive.read(checks)['writes']
             for i in r['single_preceding_writes_that_flip']]
    (origin,target), = links
    rows = archive.read(SOURCE)['rows']
    features = {r['id']:r['forecast'] for r in rows if 'leg' in r}
    delta = np.subtract(features[origin],features[target])/study.motor.SCALE
    modes = {}
    for role in ('observed','omit','paired','other'):
        args = (rows,original,origin,target,role)
        modes[role] = dict(prefix=intervention(*args,True),sequence=intervention(*args,False))
    files = (Path(__file__),Path(study.__file__),Path(study.motor.__file__),data,checks,SOURCE)
    pins = {str(f.resolve().relative_to(Path.cwd())):archive.digest(f) for f in files}
    result = dict(origin=origin,target=target,weight=float(np.exp(-.5*delta@delta)),
                  modes=modes,pins=pins,cpu=process_time()-start)
    (ROOT/'write.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['weight'],modes,result['cpu'])


if __name__=='__main__':
    run()

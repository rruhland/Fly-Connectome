"""CL1412. Independent posterior reconstruction and feedback comparison."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import steady_grip as run, free_drop_score as old, grip_pose_play_score as pose
from .steady_grip import ROOT, PANELS
from .free_drop_score import score,reference


def forecast(history,r,model):
    """Independently recover completed lessons from traces and use Cholesky."""
    anchor = reference.forecast(history,r,model)
    pairs = []
    for i,row in enumerate(history):
        label = row['lesson']['adjusted']
        if label is not None:
            q = pose.pitch(row)
            value = label-(sum(row['prefix']['origin']) if q is None else q)
            before = reference.forecast(history[:i],row,model)['estimate']
            pairs.append((before,value-before))
    if not pairs:
        return anchor
    x,y = np.array(pairs[-24:]).T
    a = anchor['estimate']
    evidence,prediction = [],[]
    for common,local,noise in ((3.4,.6,1.4),(.8,3.3,1.4),(.8,.6,3.6)):
        def kernel(diff):
            return common**2+local**2*np.exp(-diff**2/8)
        l = np.linalg.cholesky(kernel(np.subtract.outer(x,x))+np.eye(len(x))*noise**2)
        z = np.linalg.solve(l,y)
        evidence.append(-z@z/2-np.log(l.diagonal()).sum())
        prediction.append(a+np.linalg.solve(l,kernel(x-a))@z)
    return dict(estimate=float(np.average(prediction,weights=np.exp(evidence))),source=None,method='posterior')


def audit(name):
    with (run.condition(name),patch.object(reference.panel.ref.original.height,'forecast',forecast),
          patch.multiple(score.study,ROOT=ROOT/name,check=score.check)):
        score.study.audit('local')


def compare(name,files):
    ref = old.ROOT/'flight' if name=='independent' else score.ROOT/name
    a,x,c = old.load(ROOT/name,files)
    b,y,_ = old.load(ref,files)
    a['used'] = [i for i,r in x.items() if r['cue']['method']=='posterior']
    assert a['used']
    result = dict(online=a,nearest=b,paired=old.compare(a,b,x,y),cpu=c)
    if name=='independent':
        v,z,_ = old.load(old.ROOT/'vision',files)
        result.update(vision=old.compare(a,v,x,z))
    print(name,a['hits'],b['hits'],result['paired']['gain'],result['paired']['loss'])
    return result


def main():
    t = process_time()
    src = ROOT.parent/'cl1411_flight_persistence/results.json'
    files = {Path(__file__),Path(run.__file__),Path(pose.__file__),ROOT/'PROTOCOL.md',src,
             *map(Path,json.loads(src.read_text())['pins'])}
    data = {k:compare(k,files) for k in PANELS}
    result = dict(data=data,cpu=sum(p['cpu'] for p in data.values())+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()

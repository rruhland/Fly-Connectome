"""CL1351. Audit context likelihood and the effects of value retrieval."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import action_evidence as run, hold_success_score as prior
from .action_evidence import ROOT


def forecast(history,r,model,weight):
    reference = prior.panel.ref.original.panel.continuous.base
    def predict(items,row,m):
        if not row['x']:
            return dict(source=None,estimate=0.)
        choices = []
        for i,item in enumerate(items):
            if item['lesson']['adjusted'] is None or not item['x']:
                continue
            d = np.subtract(row['x'],item['x'])
            def evidence(k):
                p = np.asarray(m[k]['precision'])
                return .5*(np.linalg.slogdet(p)[1]-np.einsum('i,ij,j',d,p,d))
            match = evidence('local')
            if match<evidence('other'):
                continue
            observed = run.base.bounce_value.read(history[i]['detections'])
            score = sum(min(45.,v['rise_mm']) for v in observed if v)/45.
            y = item['lesson']['adjusted']-sum(item['prefix']['prep'][-1]['issued'])
            choices.append((-match-score,i,y+float(d@m['slope'])))
        _,idx,angle = min(choices,default=(None,None,0.))
        return dict(source=idx,estimate=angle)
    with patch.object(reference.retrieval,'predict',predict):
        return prior.forecast(history,r,model,weight)


def audit(key):
    prior.audit(key,run.study,custom=forecast)


def switches(key,result):
    left = ROOT/key/'initial'
    right = prior.ROOT/key/'initial'
    stats = result['statistics']
    changes = []
    for g in range(4):
        a,b = (prior.sim.play.read(p/f'part-{g}.json.gz')[:8] for p in (left,right))
        for x,y in zip(a,b,strict=True):
            assert x['seed']==y['seed']
            if x['cue']['source']!=y['cue']['source']:
                changes.append(x['seed'])
                break
            assert x==y
    result['first_reassignment'] = changes
    for k,s in stats.items():
        # Travel of the preparatory pitch reference between offers, in degrees.
        x = np.array(s['angles']).reshape(4,8)
        s['reposition'] = np.abs(np.diff(x,axis=1)).sum(axis=1).tolist()


def main():
    files = {Path(run.__file__),Path(__file__),ROOT/'PROTOCOL.md'}
    baseline = prior.archived(prior.ROOT/'results.json',files)
    result,cost = {},0.
    for key in run.base.MODULES:
        if not (ROOT/key/'initial/audit.json').exists():
            audit(key)
        extra = dict(distance=(prior.ROOT.name+'/'+key,baseline[key]))
        result[key],cpu = prior.compare(key,ROOT,files,baseline[key],extra)
        switches(key,result[key])
        cost += cpu
    result.update(cpu=cost,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                 for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(cost)


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()

"""CL411. Only after prequential evidence of learned response on new observations."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import observed_effect_score as audit
from .observed_effect_score import ROOT,model,trial,digest,_read,_write

ROLES = ('zero','learn','broken','reverse','constant')


def fit(files):
    path = ROOT/'results.json'
    files.add(path)
    check = _read(path)
    assert all(digest(k)==v for k,v in check['pins'].items())
    assert check['decision']['play']
    rows = audit.records(files)[0]
    state,pred = model.learn(rows)
    assert pred==check['predictions']
    w,alt = state.compile(),state.compile(True)
    mean = np.mean([model.features(r['query']) for r,y in rows],axis=0)
    return w,alt,mean


def actions(weights,query,u):
    w,alt,mean = weights
    x = model.features(query)
    modifiers = [np.zeros(10),x@w,x@alt,-x@w,mean@w]
    return np.stack([model.policy.perturb(u,np.tanh(v/.45),np.zeros(10))[0] for v in modifiers])


def run():
    path = trial.ROOT/'case-0.json.gz'
    old = trial.ROOT/'case-1.json.gz'
    files = {path,old,Path(__file__),Path(audit.__file__),Path(model.__file__),Path(trial.__file__)}
    weights = fit(files)
    def evaluate(_,x,u):
        q = query_log.pop()
        np.testing.assert_array_equal(x,model.policy.key(q))
        return actions(weights,q,u)
    query_log = []
    read = trial.read
    def record(*args):
        q,u = read(*args)
        query_log.append(q)
        return q,u
    def save(p,d):
        for r,b in zip(d['rows'],_read(old)['rows'],strict=True):
            assert (r['id'],r['leg'])==(b['id'],b['leg'])
            assert r['outcomes'][0]==b['outcomes'][0]
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(ROOT/'held.json.gz',d)
    # Use CL410's original source folder while keeping all output isolated.
    with patch.multiple(trial,read=record,test=evaluate,_write=save):
        trial.run(1)


if __name__=='__main__':
    run()

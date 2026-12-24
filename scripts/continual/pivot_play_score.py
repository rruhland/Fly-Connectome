"""CL983. Independently reconstruct Gaussian matching, conditional feedback and play."""
from pathlib import Path
import json
import math
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import pivot_play as run,mount_play_score as audit
from .pivot_play import ROOT,ROLES,fit,base
from .mount_play_score import score,job,trial,PRIOR

original = audit.rebuild


def rebuild(x,entries,k,old,model):
    if k=='original':
        return original(x,entries,'recall',old)
    fixed = original(x,[],'fixed',old)[0]
    if not x or not entries or k=='fixed':
        return fixed,0.
    values,weights = [],[]
    for obs,lesson in entries:
        diff = np.subtract(x,obs)
        def density(name):
            P = np.asarray(model[name]['precision'])
            return .5*(np.linalg.slogdet(P)[1]-np.einsum('i,ij,j',diff,P,diff))
        log_odds = density('local')-density('other')
        weights.append(float(np.exp(-np.logaddexp(0.,-log_odds))))
        delta = old['slope']*diff[0] if k=='distance' else sum(diff*model['slope'])
        values.append(float(lesson+delta))
    peak = max(weights)
    if k=='first':
        return next((v for v,w in zip(values,weights) if w>=.5),fixed),peak
    if k=='latest':
        return values[-1],peak
    lack = 1-peak
    return (sum(a*b for a,b in zip(values,weights))+lack*fixed)/(sum(weights)+lack),peak


def verify(g):
    model = json.loads(run.SOURCE.read_text())['model']
    with run.setup(),patch.multiple(audit,ROLES=ROLES,rebuild=lambda *args:rebuild(*args,model)):
        return audit.verify(g)


def grade(groups,waits,holds):
    return audit.grade(groups,waits,holds,count=6,reference='original',contrast='distance',pairs=2,fourths=1)


def main():
    start = process_time()
    prior = json.loads(run.SOURCE.read_text())
    assert all(score.base.digest(k)==v for k,v in prior['pins'].items())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {run.SOURCE,Path(__file__),ROOT/'PROTOCOL.md',PRIOR,base.learn.MODEL,job.pair.host.CAL,trial.prior.STATE,
             *[ROOT/f'part-{g}.json.gz' for g in range(4)],*[Path(m.__file__) for m in
             (run,base,base.learn,audit,fit,trial,base.throw,score,job,job.room,base.scene)]}
    result.update(groups=groups,holds=holds,waits=waits,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['credit'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['misses'],round(v['tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()

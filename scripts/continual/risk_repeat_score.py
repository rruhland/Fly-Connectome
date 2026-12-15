"""CL253. Grade the previously secondary comparison without adding test labels."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import risk_repeat as study
from .risk_repeat import prior,ROOT,digest,_read,_write


def report():
    start = process_time()
    files = study.verify()
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),prior.ROOT/'results.json'])
    files.update(Path(m.__file__) for m in (prior,prior.policy,prior.transfer,prior.job,prior.job.cap))
    before = _read(prior.ROOT/'results.json')
    assert all(digest(k)==v for k,v in before['pins'].items())
    with study.context():
        practice,test,d = prior.load(files)
        report = prior.transfer.report()
    assert not {v[0] for v in test} & {v['launch'] for v in before['records']['stock']}
    def read(i,a):
        y = d['outcome'][i,a]
        return bool(y[0]),bool(y.all())
    records = {k:prior.play(k,practice,test,read) for k in prior.ROLES}
    risk = prior.policy.Risk
    with patch.object(prior.policy,'Risk',lambda _:risk('nearest')):
        records['nearest_online'] = prior.play('online',practice,test,read)
    scores = {k:prior.summarize(r,records['stock']) for k,r in records.items()}
    near = scores['nearest']
    advance = len(near['saved'])>=2 and not near['lost'] and near['stable']>=scores['stock']['stable']
    choice = np.array([r['action']==5 for r in records['nearest']])
    original,early = d['outcome'][:,[0,5],0].T
    conditions = dict(displaced=choice&original&~early,failed_substitution=choice&~original&~early,
                      untriggered_recovery=~choice&~original&early,neither=~original&~early,
                      recovered=choice&~original&early)
    info = {k:d['launch'][v].tolist() for k,v in conditions.items()}
    return dict(advance=advance,errors=info,scores=scores,records=records,actions=report['panels'],
               branches=report['branches'],cpu=report['cpu']+process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['advance'],result['errors'],result['branches'],result['cpu'])
    for k,s in result['scores'].items():
        print(k,s['legal'],s['stable'],s['first'],s['replaced'],s['saved'],s['lost'],s['panels'])
    for p in result['actions']:
        print(p['any'])

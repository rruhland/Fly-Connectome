"""CL1588. Secondary support checks, without changing the registered selector."""
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import reply_judge as study
from .reply_judge import ROOT,SOURCE,archive


def exchanges(rows,records):
    """Distribution over static allocations with the same number of interventions."""
    indices = [i for i,r in enumerate(rows) if 'leg' in r]
    k = sum(r['action']==1 for r in records)
    scores = np.array([r['scores'] for r in rows])
    total = sum(r['score'] for r in records)
    changed = scores[:,1]-scores[:,0]
    values = np.asarray([scores[:,0].sum()+sum(changed[i] for i in draw)
                         for draw in combinations(indices,k)])
    return dict(eligible=len(indices),selected=k,observed=total,
                assignments=len(values),mean=float(values.mean()),median=float(np.median(values)),
                low=int(values.min()),high=int(values.max()),at_least=int(sum(values>=total)))


def omit_one(practice,transfer,baseline,role):
    """Reissue the whole policy after removing exactly one prior paired lesson."""
    rows = []
    for i,r in enumerate(practice):
        if 'leg' not in r:
            continue
        revised = study.replay(practice[:i]+practice[i+1:],transfer,role)
        changes = [a['id'] for a,b in zip(revised,baseline,strict=True) if a['action']!=b['action']]
        rows.append(dict(removed=r['id'],changed=changes,total=sum(a['score'] for a in revised)))
    return rows


def incremental(practice,transfer,baseline):
    """Delete one received transfer update, keeping all preceding choices fixed."""
    online = study.train(practice,'online')
    records = []
    writes = []
    for row,observed in zip(transfer,baseline,strict=True):
        if observed['action'] is None:
            continue
        f = row['forecast']
        choice,p = online.choose(f)
        assert choice==observed['action'] and p==observed['prediction']
        flips = []
        for k,(ident,*_) in enumerate(writes):
            reduced = study.train(practice,'online')
            for j,(_,x,a,paid,following) in enumerate(writes):
                if k!=j:
                    reduced.observe(x,a,paid,following)
            if reduced.choose(f)[0]!=choice:
                flips.append(ident)
        records.append(dict(id=row['id'],chosen=choice,single_preceding_writes_that_flip=flips))
        observed_update = (f,choice,observed['paid'],observed['following'])
        online.observe(*observed_update)
        writes.append((row['id'],*observed_update))
    return records


def run():
    start = process_time()
    path = ROOT/'results.json'
    d = archive.read(path)
    assert all(archive.digest(k)==v for k,v in d['pins'].items())
    source = archive.read(SOURCE)['rows']
    practice,transfer = source[:12],source[12:]
    null,omitted = {},{}
    for role in ('online','frozen'):
        records = d['records'][role]
        null[role] = exchanges(transfer,records)
        omitted[role] = omit_one(practice,transfer,records,role)
    influence = incremental(practice,transfer,d['records']['online'])
    files = (Path(__file__),path,SOURCE,Path(study.__file__))
    pins = {str(f.resolve().relative_to(Path.cwd())):archive.digest(f) for f in files}
    result = dict(static=null,omit=omitted,writes=influence,pins=pins,cpu=process_time()-start)
    (ROOT/'checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(null,omitted,influence,result['cpu'])


if __name__=='__main__':
    run()

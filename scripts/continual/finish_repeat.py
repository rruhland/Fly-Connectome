"""CL752. Finish each right-censored release without altering the CL751 screen."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import (shaft_repeat as study,shaft_repeat_score as audit,
               complete_offer as complete,long_offer_score as base)

ROOT=Path('artifacts/cl752_finish_repeat')
LAST=1800
old=study.study


def pending():
    for i in range(4):
        for row in old.play.read(study.ROOT/f'part-{i}.json.gz'):
            if row['end'] is None:
                yield row


def finish(r):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=old.play.desk.residual.fit(old.play.desk.residual.pairs()[:4],False)
    key=study.conditions(r['seed']-75101)
    with patch.object(old.long_offer,'LAST',LAST),old.play.engine('shaft_control') as engine:
        extended=old.offer(key,r['role'],model,engine)
        extended=json.loads(json.dumps(extended))
        tail=complete.compare(r,extended)
        assert list(old.shaft_view.estimates(extended))==[t['obs']['shaft'] for t in extended['trace']]
        base.verify(extended,old.prior.exchange(engine,r['sign'],r['swap']))
        g=base.metrics(extended)
    path=ROOT/f"{r['seed']}-{r['role']}.json.gz"
    old.play.save(path,tail)
    print(r['seed'],r['role'],g['longest'],g['end'],'CPU',process_time()-start,flush=True)
    return dict(g,sign=r['sign'],swap=r['swap']),str(path),sha256(path.read_bytes()).hexdigest()


def describe(r):
    run=best=0
    lo=hi=None
    for j,ok in enumerate(r['active']):
        run=run+1 if ok else 0
        if run>best:
            best=run
            lo,hi=j-run+1,j
    if not best:
        return dict(seed=r['seed'],role=r['role'],length=0)
    contacts=r['contacts'][lo:hi+1]
    heights=[a[1] for a in contacts]
    return dict(seed=r['seed'],role=r['role'],length=best,indices=[lo+1,hi+1],
                start=contacts[0][3],last=contacts[-1][3],height=median(heights),
                within=sum(abs(h-160)<=20 for h in heights),minimum=min(heights),maximum=max(heights),
                speed=min(a[0] for a in contacts),end=r['end'],travel=r['travel'],ready=r['ready'])


def main():
    with ProcessPoolExecutor(max_workers=3) as workers:
        tails=list(workers.map(finish,pending()))
    initial=json.loads((study.ROOT/'results.json').read_text())
    for path,h in initial['hashes'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
    groups=initial['groups']
    hashes={}
    detail=[]
    for record,path,digest in tails:
        hashes[path]=digest
        group=groups[record['role']]
        j=next(i for i,r in enumerate(group) if r['seed']==record['seed'])
        assert group[j]['end'] is None
        group[j]=record
        detail.append(describe(record))
    scores={k:audit.summarize(g) for k,g in groups.items()}
    effects={k:audit.compare(groups['center'],groups[k]) for k in ('drift','original')}
    print(detail)
    for k,s in scores.items():
        print(k,s['all_active'],s['at_least'],s['best'],s['ends'],s['near_end'],s['median_run'])
    result=dict(scores=scores,extensions=detail,groups=groups,effects=effects,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()

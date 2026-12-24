"""CL763. Audit CL762 completions and retain every earlier terminal path."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import rebound_switch as study, complete_offer as old, lift_interval_score as audit
from .finish_repeat import describe

ROOT=Path('artifacts/cl763_switch_ends')
LAST=1800


def pending(data):
    for p,h in data['hashes'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h
        for r in study.play.read(Path(p)):
            if r['end'] is None:
                yield r


def finish(r):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    key=study.study.conditions(r['seed']-75901,r['flex'])
    model=study.play.desk.residual.fit(study.play.desk.residual.pairs()[:4],False)
    with patch.object(study.play.desk,'World',study.law(r['level'])),\
         patch.object(audit.motor.long_offer,'LAST',LAST),study.play.engine(study.study.SCRIPT) as engine:
        row=audit.motor.offer(key,r['role'],model,engine)
        row=json.loads(json.dumps(row))
        tail=old.compare(r,row)
        audit.verify(row,engine)
    p=path(r)
    study.play.save(p,tail)
    g=audit.base.metrics(row)
    added=dict(describe(g),flex=r['flex'],level=r['level'],extra=len(g['active'])-len(r['contacts']),
               later_active=sum(ok and h[3]>2 for ok,h in zip(g['active'],g['contacts'])))
    print(p,g['longest'],g['end'],'CPU',process_time()-start,flush=True)
    return dict(g,swap=r['swap'],sign=r['sign']),added,str(p),sha256(p.read_bytes()).hexdigest()


def path(r):
    return ROOT/f"{r['seed']}-{int(r['flex'])}-{r['level']}.json.gz"


def main():
    data=json.loads((study.ROOT/'results.json').read_text())
    records=data['records']
    hashes,detail={},[]
    with ProcessPoolExecutor(4) as pool:
        for g,note,p,h in pool.map(finish,pending(data)):
            hashes[p]=h
            rows=records[str(note['level'])]
            i,=[j for j,r in enumerate(rows) if (r['seed'],r['flex'])==(g['seed'],g['flex'])]
            assert rows[i]['end'] is None
            rows[i]=g
            detail.append(note)
    assert len(detail)==13
    for g in records.values():
        for r in g:
            r.pop('full',None)  # CL762 counted only writes before its own cutoff.
    scores={k:audit.previous.summarize(g) for k,g in records.items()}
    result=dict(scores=scores,records=records,extensions=detail,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,s in scores.items():
        print(k,s['all_active'],s['median_run'],s['at_least'],s['best'],s['ends'],s['terminal_ready'])


if __name__=='__main__':
    main()

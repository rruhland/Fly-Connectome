"""CL750. Extend all unfinished CL749 flights and keep every original offer."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_control as study, long_offer as long, long_offer_score as base

ROOT=Path('artifacts/cl750_complete_offer')
LAST=360


def originals():
    expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
    for path,h in expected.items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
        yield from study.play.read(Path(path))


def open_rows():
    return [r for r in originals() if r['end'] is None]


def compare(a,b):
    assert a['seed']==b['seed'] and a['role']==b['role']
    n,m=len(a['trace']),len(a['detections'])
    assert a['trace']==b['trace'][:n] and a['detections']==b['detections'][:m]
    assert len(b['contacts'])>=len(a['contacts'])
    for x,y in zip(a['contacts'],b['contacts']):
        assert x['rise']<=y['rise'] and dict(x,rise=y['rise'])==y
    return dict(seed=b['seed'],role=b['role'],trace=b['trace'][n:],
                detections=b['detections'][m:],end=b['end'],contacts=b['contacts'])


def run(i):
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    row=open_rows()[i]
    model=study.play.desk.residual.fit(study.play.desk.residual.pairs()[:4],False)
    with patch.object(long,'LAST',LAST),study.play.engine('shaft_control') as engine:
        key=study.conditions(row['seed']-74901)
        record=study.offer(key,row['role'],model,engine)
    tail=compare(row,json.loads(json.dumps(record)))
    study.play.save(ROOT/f'part-{i}.json.gz',tail)
    print(row['seed'],row['role'],base.metrics(record)['longest'],record['end'],'CPU',process_time()-t)


def main():
    groups={k:[] for k in study.ROLES}
    extensions=[]
    hashes={}
    with patch.object(long,'LAST',LAST),study.play.engine('shaft_control') as engine:
        for r in originals():
            if r['end'] is None:
                path=ROOT/f'part-{len(extensions)}.json.gz'
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                tail=study.play.read(path)
                original=r
                r=base.join(r,tail)
                assert tail==compare(original,r)
                assert list(study.shaft_view.estimates(r))==[t['obs']['shaft'] for t in r['trace']]
                base.verify(r,study.prior.exchange(engine,r['sign'],r['swap']))
                extensions.append(dict(seed=r['seed'],role=r['role'],before=base.metrics(original)['longest'],
                                       after=base.metrics(r)['longest'],end=r['end']))
            groups[r['role']].append(base.metrics(r))
    print(extensions)
    scores={k:base.summarize(g) for k,g in groups.items()}
    for k,s in scores.items():
        print(k,s['all_active'],s['at_least'],s['best'],s['ends'],s['near_end'],
              s['motion']['actual'],s['median_post_stop_deg'])
    (ROOT/'results.json').write_text(json.dumps(dict(scores=scores,extensions=extensions,groups=groups,
                                                     hashes=hashes),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        main()

"""CL754. Complete and audit the only new open CL753 drop."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import repeat_settling as study,finish_repeat as old

ROOT=Path('artifacts/cl754_finish_flex')


def pending(data):
    for p,h in data['hashes'].items():
        path=Path(p)
        assert sha256(path.read_bytes()).hexdigest()==h
        for r in study.motor.play.read(path):
            if r['end'] is None:
                yield r


def main():
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    data=json.loads((study.ROOT/'results.json').read_text())
    r,=pending(data)
    assert r['seed']==75121 and r['flex'] and r['kind']=='single' and r['role']=='center'
    motor=study.motor
    key=dict(study.previous.conditions(r['seed']-75101),flex=True)
    model=motor.play.desk.residual.fit(motor.play.desk.residual.pairs()[:4],False)
    with patch.object(motor.long_offer,'LAST',old.LAST),motor.play.engine('shaft_control') as engine:
        extended=motor.offer(key,r['role'],model,engine)
        extended=json.loads(json.dumps(extended))
        tail=old.complete.compare(r,extended)
        assert list(motor.shaft_view.estimates(extended))==[t['obs']['shaft'] for t in extended['trace']]
        old.base.verify(extended,motor.prior.exchange(engine,r['sign'],r['swap']))
    path=ROOT/'75121-flex.json.gz'
    motor.play.save(path,tail)
    g=old.base.metrics(extended)
    summarize(data,g,path)
    print('CPU',process_time()-start)


def summarize(data,g,path):
    earlier=json.loads((old.ROOT/'results.json').read_text())
    rigid,=[x for x in earlier['groups']['center'] if x['seed']==75109]
    for p,h in earlier['hashes'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h
    groups={}
    for row in sorted(data['records'],key=lambda r:r['seed']):
        key=row['kind']+('_flex' if row['flex'] else '_rigid')
        value=row
        if row['end'] is None:
            assert row['kind']=='single'
            value=g if row['flex'] else rigid
            assert value['seed']==row['seed']
        groups.setdefault(key,[]).append(value)
    scores={k:old.audit.summarize(rows) for k,rows in groups.items()}
    result=dict(scores=scores,extension=old.describe(g),record=g,
                hashes={str(path):sha256(path.read_bytes()).hexdigest()})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['extension'])
    for k,s in scores.items():
        print(k,s['all_active'],s['target_hits'],s['median_run'],s['best'],s['ends'],s['terminal_ready'])


if __name__=='__main__':
    main()

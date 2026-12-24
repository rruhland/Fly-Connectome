"""CL747. Anchor the retained comparator at exactly the same prefix."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import (face_policy as motor, face_policy_score as audit, face_response as predictor,
               long_offer, exposure_play as play)

ROOT=Path('artifacts/cl747_snapshot')


def prefix(i):
    starts=[r for r in long_offer.source(i) if r['role']=='online'][:2]
    state=starts[-1]['memory']
    assert state['n']==2
    return starts,state


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    t=process_time()
    _,state=prefix(i)
    with patch.object(play,'rig_for',motor.old.rig_for),play.engine('face_policy') as engine:
        records=[motor.offer(motor.conditions(i,j),'frozen',model,engine,state) for j in range(2,6)]
    play.save(ROOT/f'part-{i}.json.gz',records)
    print('CPU',process_time()-t)


def main():
    old=json.loads((motor.ROOT/'results.json').read_text())
    groups=old['groups']
    original=groups.pop('frozen')
    frozen=[]
    hashes={}
    with patch.object(play,'rig_for',motor.old.rig_for),play.engine('face_policy') as engine:
        for i in range(4):
            starts,state=prefix(i)
            frozen.extend(dict(g,role='frozen') for g in groups['online'] if g['history']==i and g['index']<2)
            path=ROOT/f'part-{i}.json.gz'
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            refs=[r for r in long_offer.source(i) if r['role']=='early']
            for j,row in zip(range(2,6),play.read(path),strict=True):
                key=motor.conditions(i,j)
                assert all(row[k]==v for k,v in key.items()) and row['role']=='frozen'
                step=motor.exchange(engine,key,state)
                audit.base.check(row,step,authorization='verified',frequency=1.27 if key['swap'] else 1.)
                for p,r in zip(predictor.packets(row),row['trace'],strict=True):
                    assert p['frames']==r['obs']['frames'] and p['now']==r['obs']['now']
                    assert r['coef']==row['trace'][0]['coef']
                assert state['A']==row['memory']['A'] and state['b']==row['memory']['b']
                assert engine('save',{})==row['memory']
                first=row['trace'][0]['coef']
                assert first==next(r for r in long_offer.source(i)
                                   if r['role']=='online' and r['seed']==74503+6*i)['trace'][0]['coef']
                frozen.append(dict(audit.flight.detail(row,refs[j]),sign=row['sign'],history=i,index=j))
    groups['frozen']=frozen
    result=audit.summary(groups)
    pred=predictor.run('face_snapshot')
    old_pred=json.loads((predictor.ROOT/'results.json').read_text())
    for x,y in zip(pred['records'],old_pred['records'],strict=True):
        for k in predictor.METHODS:
            if k!='frozen' and k in x:
                assert x[k]==y[k]
    print(pred['panels']['later']['frozen'],pred['passed'])
    data=dict(prediction=pred,summary=result,frozen=frozen,hashes=hashes,
              versus_pooled_freeze=audit.compare(frozen,original))
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        main()

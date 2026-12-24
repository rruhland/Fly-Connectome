"""CL770. Prequential evaluation with matched real and synthetic command logs."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

import numpy as np
from . import exposure_play as io, table_tool, reference_motion, motion_recall, real_envelope

ROOT=Path('artifacts/cl770_response_population')


def checked(root,field):
    hashes=json.loads((root/'results.json').read_text())[field]
    for path,h in sorted(hashes.items()):
        assert sha256(Path(path).read_bytes()).hexdigest()==h
        yield io.read(Path(path))


def training():
    records=[r for part in checked(table_tool.ROOT,'training') for r in part['records']]
    assert len(records)==32
    return [[dict(q=t['q'],u=t['u']) for t in r['reads']] for r in records]


def panels():
    records=[r for part in checked(reference_motion.ROOT,'hashes') for r in part if r['role']=='gradual']
    for f in (False,True):
        data=sorted([r for r in records if r['flex']==f],key=lambda r:r['seed'])
        assert [r['seed'] for r in data]==list(range(76901,76909))
        yield [motion_recall.public(r) for r in data]
    public,_=real_envelope.public_rows()
    yield [[dict(q=q.tolist(),u=u.tolist()) for q,u in zip(r.encoder,r.target,strict=True)]
           for r,_ in public.values()]


def evaluate(row,pred):
    q,u=(np.asarray([r[k] for r in row]) for k in ('q','u'))
    du=np.diff(u,axis=0,prepend=np.zeros((1,3)))[:-1]
    error=np.diff(q,axis=0)-np.asarray(pred)[1:]
    moved=du!=0
    pending=np.array([moved[max(0,k-7):k+1].any() for k in range(len(du))])
    indices=np.flatnonzero(pending)
    assert len(indices)>=6
    early=indices[:6]
    def mae(x):
        return float(np.mean(abs(x))) if x.size else None
    return dict(early=mae(error[early]),vertical=mae(error[early]@motion_recall.room.LEVER*30000),
                full=mae(error),later=mae(error[indices[6:]]),held=mae(error[~moved]),
                changed=mae(error[moved]),curve=abs(error[early]).mean(axis=1).tolist())


def summarize(g):
    return {k:mean(r[k] for r in g if r[k] is not None)
            for k in ('early','vertical','full','later','held','changed')}


def report():
    inputs=list(panels())
    out=json.loads(subprocess.check_output(['node','scripts/continual/response_population.cjs'],
                          input=json.dumps(dict(training=training(),panels=inputs)),text=True))
    scored=[]
    for rows,group in zip(inputs,out['result'],strict=True):
        scored.append({k:[evaluate(row,p) for row,p in zip(rows,pred,strict=True)]
                       for k,pred in group.items()})
    records={k:scored[0][k]+scored[1][k] for k in scored[0]}
    def subset(seq,keep=lambda i:True):
        return {k:summarize([r for i,r in enumerate(g) if keep(i)]) for k,g in seq.items()}
    stats=dict(all=subset(records),rigid=subset(scored[0]),flex=subset(scored[1]),real=subset(scored[2]),
               first=subset(records,lambda i:i%8==0),switch=subset(records,lambda i:i%8 in (2,4,6)),
               same=subset(records,lambda i:i%2==1))
    trim={}
    for k in records:
        gains=[sum(records[k][i]['early']-records['carry'][i]['early'] for i in (j,j+8)) for j in range(8)]
        trim[k]=dict(gains=gains,trim=(sum(gains)-max(gains))/14)
    a=stats['all']
    carry=a['carry']
    passed=(all(carry['early']<=.9*a[k]['early'] for k in ('reset','fixed','rotate'))
            and all(carry['early']<a[k]['early'] for k in ('iso','cold'))
            and all(stats[k]['carry']['early']<stats[k]['reset']['early'] for k in ('rigid','flex'))
            and carry['vertical']<=a['reset']['vertical'] and trim['reset']['trim']>0)
    return dict(passed=passed,stats=stats,trim=trim,records=records,desk=scored[2]),out['prior']


if __name__=='__main__':
    start=process_time()
    data,prior=report()
    for name,obj in [('prior',prior),('results',data)]:
        (ROOT/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(data['passed'])
    for k,r in data['stats']['all'].items():
        print(k,*(round(v,5) for v in r.values()),'real',*(round(v,5) for v in data['stats']['real'][k].values()))
    print('CPU',process_time()-start)

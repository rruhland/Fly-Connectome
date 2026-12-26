"""CL1404. Offline interventions on the location of the independent pitch stop."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import pending_motion_score as prior
from .pending_motion_score import train,model,fork,source,PRIOR

ROOT = Path('artifacts/cl1404_reference_room')
BOUNDS = ('original','center','up','down','both')
ORDER = ('old','gradual','direct','table')
REF = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'


def edges(o,condition):
    if condition=='original':
        return np.maximum(-34,-34-o),np.minimum(34,34-o)
    assert condition in BOUNDS
    return (-20 if condition in ('up','both') else -34,20 if condition in ('down','both') else 34)


def branch(r,w,limits):
    # The translated control coordinate never moves the initial physical arm.
    p = np.array(r['params'])
    o = p[111:114]
    a = np.array([r['response']]*3+[PRIOR[:,:3].sum(1)])
    tape = np.tile(np.array(r['commands'][0],float),(4,1,1))
    lo,hi = limits
    time,ratio = r['time'],.55
    start = train.fit.prepare(r,tape[0])
    u = v = np.zeros((4,3))
    for j in range(r['lock'],r['length']):
        if r['update'] and j==r['update'][0]:
            _,time,ratio = r['update']
        h = time-j
        d = model.motor.change(model.W,h,ratio,r['incoming'],a,train.ZERO,u,v) if h>=-10 else np.zeros_like(v)
        later = start and j>=start[0]
        if not later and h>=-10:
            delta = train.adjust(w,h,ratio,r['incoming'],a,u,v,np.zeros_like(u))
            d = np.clip(np.floor(d+delta+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        step = train.base.base(train.fit.data.W,h,ratio,r['incoming'],.62,u,v,d)
        if later:
            t = start[1]-j
            x = model.motor.change(train.NEXT,t,ratio,r['incoming'],a,train.ZERO,u,v) if t>=-10 else np.zeros_like(v)
            step[1:] = train.base.gradual(train.fit.data.W,t,ratio,r['incoming'],.62,u,v,x)[1:]
        y = np.clip(u+step,lo,hi)
        tape[:,j,1:4] = y+o
        u,v = y,y-u
    tape[:,r['length']:,1:4] = (o+u)[:,None]
    assert abs(tape-p[110:115]).max()<=34 and abs(np.diff(tape,axis=1)).max()<=8
    return tape


def probe(test,r,w):
    o = np.array(r['params'][111:114])
    tapes = np.array([branch(r,w,edges(o,k)) for k in BOUNDS])
    np.testing.assert_array_equal(tapes[0,1],r['commands'][0])
    u = tapes.reshape(-1,*tapes.shape[-2:])
    y = test(r['params'],u)
    h = model.base.power(y).reshape(len(BOUNDS),len(ORDER))
    cost = model.costs(u,(r,np.array(r['params']))).reshape(len(BOUNDS),len(ORDER),3)
    return dict(seed=r['seed'],origin=o.tolist(),runs=h.tolist(),cost=cost.tolist(),
                changed=(tapes!=tapes[:1]).any((2,3)).tolist(),rise=y[:,1:4,1].reshape(len(BOUNDS),len(ORDER),3).tolist())


def main():
    t = process_time()
    src = prior.ROOT/'results.json'
    ref = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,ref['pins'])}
    w = np.zeros((4,train.N))
    w[2] = json.loads(prior.MODEL.read_text())['trained']['direct']['w']
    groups = {}
    with fork.runtime() as test:
        for name in source.play.GROUPS:
            items = [r for r in json.loads(source.DATA.read_text())['rows'] if 'params' in r and r['history']==name]
            rows = [probe(test,r,w) for r in items]
            h = np.array([r['runs'] for r in rows])
            assert h[:,0,1:3].tolist()==[r['runs'][:2] for r in ref['sets'][name]['rows']]
            s = dict(hits=h.sum(0).tolist(),pairs=(h>=2).sum(0).tolist(),triples=(h>=3).sum(0).tolist(),
                     better=(h>h[:,:1]).sum(0).tolist(),worse=(h<h[:,:1]).sum(0).tolist(),
                     costs=np.mean([r['cost'] for r in rows],axis=0).tolist(),
                     changed=np.sum([r['changed'] for r in rows],axis=0).tolist())
            groups[name] = dict(stats=s,rows=rows)
            print(name,s['hits'],s['triples'])
    result = dict(order=ORDER,limits=BOUNDS,source=REF,groups=groups,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()

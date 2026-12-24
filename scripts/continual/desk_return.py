"""CL858. Write back only public pitch motion and resume the native table learner."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import sys
from time import process_time
import numpy as np
from . import return_labels as job

ROOT=Path('artifacts/cl858_desk_return')
STATE=ROOT/'state.json.gz'
ROLES=('baseline','native','clock','confidence')
SOURCE=Path('artifacts/cl854_response_recall')
ORIGINAL=job.STATE


def observations(row):
    tape=row['prefix']['prep']+row['trace']
    unit=(360/4096)*10
    q=np.array([t['encoder'] for t in tape])/unit
    issued=np.array([t['issued'][1:4] for t in tape])/unit
    ref=np.vstack([np.zeros((1,3)),issued[:-1]])
    delta=issued-ref
    assert abs(delta).max()<.800001
    past=np.vstack([np.zeros((1,3)),delta[:-1]])
    earlier=np.vstack([np.zeros((1,3)),past[:-1]])
    velocity=np.diff(q,axis=0,prepend=q[:1])
    return ref,np.stack([q-ref,velocity,past,earlier],axis=1),delta


def contribution(rows,n,ratio):
    gram=np.zeros((n,8,8))
    rhs=np.zeros((n,8))
    count=0
    for row in rows:
        ref,features,labels=observations(row)
        features[:,0]*=ratio
        for h in range(1,min(len(ref),n//ratio+1)):
            i=h*ratio-1
            x=np.concatenate((((ref[h:]-ref[:-h])/h)[:,None],features[h:,:3],features[:-h]),axis=1)
            gram[i]+=np.einsum('tij,tkj->ik',x,x)
            rhs[i]+=np.einsum('tij,tj->i',x,labels[:-h])
            count+=labels[:-h].size
    return gram,rhs,count


def acquire():
    pins={}
    def read(p):
        data=p.read_bytes()
        pins[str(p)]=sha256(data).hexdigest()
        return json.loads(gzip.decompress(data))
    before=read(ORIGINAL)
    for k,value in before['pins'].items():
        assert sha256(Path(k).read_bytes()).hexdigest()==value
    g,b=map(np.asarray,before['roles']['baseline'])
    c=np.linalg.solve(g,b[...,None])[...,0]
    rows=[r for stream in (0,1) for r in read(SOURCE/f'part-{stream}-1.json.gz') if r['role']=='recall']
    assert [r['seed'] for r in rows]==list(range(85401,85419))
    gn,bn,native=contribution(rows,len(g),1)
    gc,bc,clock=contribution(rows,len(g),2)
    confidence=b+(gc@c[...,None])[...,0]
    np.testing.assert_allclose(np.linalg.solve(g+gc,confidence[...,None])[...,0],c,atol=1.e-10,rtol=1.e-10)
    arms=dict(baseline=(g,b),native=(g+gn,b+bn),clock=(g+gc,b+bc),confidence=(g+gc,confidence))
    pins.update({str(p):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).relative_to(Path.cwd()),ROOT/'PROTOCOL.md')})
    return dict(roles={k:[v.tolist() for v in pair] for k,pair in arms.items()},
                labels=dict(native=native,clock=clock),ids=before['ids'],pins=pins)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    start=process_time()
    slot=int(sys.argv[1])
    if slot==-1:
        data=acquire()
        STATE.write_bytes(gzip.compress(json.dumps(dict(data,cpu=process_time()-start),allow_nan=False).encode(),mtime=0))
        print(data['labels'])
    else:
        with patch.multiple(job,ROOT=ROOT,STATE=STATE,ROLES=ROLES):
            job.run(slot)

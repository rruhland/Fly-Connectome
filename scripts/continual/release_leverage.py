"""CL1380. Change release location and movement onset in physics replay only."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import response_choice as choice, speed_loss as laws

ROOT = Path('artifacts/cl1380_release_leverage')
OFFSETS = list(range(-45,46,15))
DELAYS = (0,1,2)


def commands(row):
    tape = np.asarray(row['commands'][0])
    lock,stop = row['lock'],row['length']
    origin = np.rint(row['params'][110:115]).astype(int)
    assert (tape[:lock]==origin).all()
    u = np.broadcast_to(tape,(len(DELAYS),*tape.shape)).copy()
    for d in DELAYS:
        idx = np.arange(len(tape))-d
        u[d,:,1:4] = np.where(idx[:,None]<0,origin[1:4],tape[np.minimum(idx,stop-1),1:4])
    np.testing.assert_array_equal(u[0],tape)
    assert (u[:,:lock]==origin).all()
    assert np.abs(np.diff(u,axis=1,prepend=np.broadcast_to(origin,(len(u),1,5)))).max()<=8
    assert abs(u).max()<=34 and abs(u-origin).max()<=34
    return u


def shift(p,mm):
    out = np.array(p,float)
    out[116] += mm/1000.
    return out


def pilot(test,r):
    u = commands(r)
    h = np.stack([test(shift(r['params'],mm),u) for mm in OFFSETS])
    n = laws.power(h.reshape(-1,*h.shape[-2:])).reshape(len(OFFSETS),len(u))
    return dict(seed=r['seed'],room=r['group'],level=r['level'],delta=r.get('delta',0),
                hits=h[:,:,:3].tolist(),runs=n.tolist())


def summary(rows):
    n = np.array([r['runs'] for r in rows])
    h = np.array([r['hits'] for r in rows])
    j = OFFSETS.index(0)
    original = n[:,j:j+1,:1]
    s = dict(total=n.sum(0).tolist(),pairs=(n>=2).sum(0).tolist(),
             gain=np.maximum(0,n-original).sum(0).tolist(),loss=np.maximum(0,original-n).sum(0).tolist(),
             each=int(n[:,:,0].max(1).sum()),contacts={})
    for i in (1,2):
        table = s['contacts'][i] = []
        for k in range(len(OFFSETS)):
            a,b = h[:,j,0,i],h[:,k,0,i]
            common = (a[:,3]>0)&(b[:,3]>0)
            table.append(dict(touch=int((b[:,3]>0).sum()),common=int(common.sum()),
                              gain=int(((a[:,3]==0)&(b[:,3]>0)).sum()),
                              loss=int(((b[:,3]==0)&(a[:,3]>0)).sum()),
                              median_change=np.median(1000*(b[common,:3]-a[common,:3]),0).tolist() if common.any() else None))
    return s


def main():
    t = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(laws.__file__)}
    panels = {}
    with ExitStack() as stack:
        tests = laws.plants(stack)
        for name,path in [('short',laws.start.DATA),('changed',choice.DATA)]:
            data = json.loads(path.read_text())
            src = path.parent/'results.json'
            files.update([src,path,*map(Path,json.loads(src.read_text())['pins'])])
            audits,rows = {},[]
            for k,d in laws.DELTA.items():
                batch = [r for r in data['rows'] if 'params' in r and r.get('delta',0)==d]
                if batch:
                    audits[k] = laws.fork.verify(tests[k],batch)
                    rows.extend(pilot(tests[k],r) for r in batch)
            rows.sort(key=lambda r:r['seed'])
            assert len(rows)==31
            stats = {key:summary(group) for key,group in [('all',rows),
                *[(g,[r for r in rows if r['room']==g]) for g in range(4)],
                *[(sign,[r for r in rows if (r['level']+r['delta']<.6)==weak]) for sign,weak in [('low',True),('high',False)]]]}
            for key,s in stats.items():
                print(name,key,np.array(s['total']).T.tolist(),s['each'])
            panels[name] = dict(stats=stats,audits=audits,rows=rows)
    result = dict(offsets=OFFSETS,delays=DELAYS,panels=panels,cpu=process_time()-t,
                 pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()

"""CL679. Check paired coverage and change of the actual encoder response."""
from pathlib import Path
from time import process_time
import numpy as np
from . import paired_dynamics as job
from .paired_dynamics import ROOT,worker,digest,source


def data(files):
    for slot in range(4):
        paths = [root/f'case-{slot}.json.gz' for root in (source.ROOT,ROOT)]
        files.update(paths)
        original,changed = map(worker._read,paths)
        assert all(digest(k)==v for d in (original,changed) for k,v in d['pins'].items())
        assert changed['setup']['factor']==job.FACTOR
        for a,b in zip(original['rows'],changed['rows'],strict=True):
            assert (a['id'],a['leg'])==(b['id'],b['leg'])
            for j,(n,m) in enumerate(zip(a['steps'],b['steps'],strict=True)):
                end = min(n,m)
                assert end>0 and a['u'][j][:end]==b['u'][j][:end]
                assert a['q'][j][0]==b['q'][j][0]
                yield a,b,j,end


def report():
    start = process_time()
    files = {Path(job.__file__),Path(__file__),ROOT/'PROTOCOL.md'}
    ids,delta,wins = set(),[],[]
    for a,b,j,n in data(files):
        ids.add(a['id'])
        delta.append(np.subtract(b['q'][j][:n],a['q'][j][:n]))
        wins.append([d['side'][j]!=0 for d in (a,b)])
    assert len(delta)==560 and len(ids)==32
    x = np.vstack(delta)
    y,z = np.array(wins).T
    rms = float(np.mean(x*x)**.5)
    result = dict(launches=len(ids),common=len(x),rms=rms,axis=np.mean(x*x,axis=0)**.5,
                  legal=[int(y.sum()),int(z.sum())],saved=int((z&~y).sum()),lost=int((y&~z).sum()),
                  passed=bool(len(x)>=20000 and rms>.002 and (y!=z).sum()>=10))
    result['axis'] = result['axis'].tolist()
    print(result)
    cpu = sum(worker._read(ROOT/f'case-{slot}.json.gz')['cpu'] for slot in range(4))
    worker._write(ROOT/'results.json',dict(**result,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()

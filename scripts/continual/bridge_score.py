"""CL636–637. Reconstruct every command from the public record."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import bridge_trials as job
from .bridge_trials import ROOT,ROLES,worker,digest,cuts,engine,bridge


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}


def practice():
    start = process_time()
    files = {Path(__file__)}
    rows = bridge.load(files)
    cpu = sum(worker._read(bridge.practice.ROOT/f'case-{i}.json.gz')['cpu'] for i in range(4))
    u = np.array([r['u'] for r in rows])
    n = np.array([r['checked'] for r in rows])
    mask = np.arange(u.shape[2])[None,:]<n[:,None]
    z = np.any(u[:,5]!=u[:,7],axis=2)&mask
    y = np.array([r['side'] for r in rows])!=0
    result = dict(cpu=cpu+process_time()-start,legal=y.sum(0).tolist(),launches=len(set(r['id'] for r in rows)),
            opportunities=len(rows),changed=int(z.any(1).sum()),first=int(z[:,0].sum()),ticks=int(z.sum()),
            checked=int(n.sum()),seen=int(sum(sum(r['steps']) for r in rows)),pins=pins(files))
    print({k:v for k,v in result.items() if k!='pins'})
    worker._write(bridge.practice.ROOT/'results.json',result)


def check(row,case,train,limits,model):
    s,p,tick,j,r,h = case
    key = np.r_[r['choice']['f'],r['choice']['key']]
    assert (row['id'],row['leg'],row['key'],row['game'])==(p['card']['id'],j,key.tolist(),int(s['index'][0]))
    engine.check(p,j,dict(side=row['side'][0],hit=row['hit'][0]))
    tape = cuts.command(train,p,tick,r)
    np.testing.assert_array_equal(np.asarray(row['awards'])[:,0],np.asarray(row['side'])!=0)
    actors = job.actors(model,key,tape)
    for act,n,u,q in zip(actors,row['steps'],row['u'],row['q'],strict=True):
        refs = bridge.references(np.array(u[:n]),s['ref'][:5],limits)
        np.testing.assert_array_equal(q[0],h['q'])
        for k in range(n):
            command = act(k,np.asarray(q[k]),refs[k])
            if not np.array_equal(command,u[k]):
                raise ValueError((row['id'],j,k,command,u[k]))
        assert not np.any(u[n:])
    return {k:v for k,v in row.items() if k not in ('q','u')}


def stats(rows,roles=ROLES):
    a = np.array([r['awards'] for r in rows],bool)
    y = a[:,:,0]
    assert not a[~y,1:].any()
    hit = np.array([r['hit'] for r in rows])
    return {k:dict(legal=int(v.sum()),stable=int(a[:,i].all(1).sum()),hit=int(hit[:,i].sum()),
                   saves=int((v&~y[:,0]).sum()),losses=int((~v&y[:,0]).sum()))
            for i,(k,v) in enumerate(zip(roles,y.T,strict=True))}


def passed(result):
    f = result['full']
    return f['legal']>=50 and f['stable']>=40 and all(f[k]>result[r][k]
        for k in ('legal','stable') for r in ('average','broken'))


def report():
    sys.setrecursionlimit(6000)
    practice()
    start = process_time()
    files = {Path(__file__),Path(job.__file__),engine.motor.BANK}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = bridge.Bank(files,limits)
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for row,case in zip(d['rows'],cuts.cases(slot,files),strict=True):
            assert row['slot']==slot
            rows.append(check(row,case,train,limits,model))
    result = stats(rows)
    assert len(rows)==93 and result['rolling']['legal']==69
    print(result,passed(result))
    worker._write(ROOT/'results.json',dict(rows=rows,result=result,passed=passed(result),
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

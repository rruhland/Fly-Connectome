"""CL1403. Recompute the joint proposals on fixed public histories."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import pending_motion as train, pitch_space as source
from .pending_motion import ROOT, MODEL, fork, model, PRIOR

ORDER = ['original','direct','pending','table_signal','wrong_signal','all_table']


def kernels():
    result = {}
    for name in source.play.GROUPS:
        for g in range(4):
            profile = train.source.arm.Profile()
            with gzip.open(source.play.ROOT/name/'local'/f'part-{g}.json.gz') as f:
                for row in json.load(f)[:8]:
                    data = train.source.export.convert(row)
                    if data['active'] is None:
                        continue
                    result[row['seed']] = profile.model.w.reshape(3,8).copy()
                    profile.follow(train.source.report.native(data)[0])
    return result


def probe(test,r,k,trained):
    direct,pending = [np.array(trained[j]['w'])[None] for j in ['direct','pending']]
    np.testing.assert_allclose(k[:,:3].sum(1),r['response'],atol=1.e-9,rtol=0)
    initial = dict(r,response=PRIOR[:,:3].sum(1))
    u = np.concatenate([train.play(np.vstack([np.zeros(train.N),direct,pending]),r,k),
                        train.play(pending,r,PRIOR),train.play(pending,r,np.roll(k,1,axis=0)),
                        train.play(pending,initial,PRIOR)])
    np.testing.assert_array_equal(u[0],r['commands'][0])
    p = np.array(r['params'])
    assert abs(u).max()<=34 and abs(u-p[110:115]).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    out = test(p,u)
    v,z = out[:,1:,:2].transpose(2,0,1)
    counts = [np.cumprod((v>.05)&(z>=mm/1000),axis=1).sum(1).tolist() for mm in range(35,56,5)]
    return dict(seed=r['seed'],level=r['level'],offer=r['offer'],runs=counts[2],levels=counts,
                costs=model.costs(u,(r,p)).tolist(),contacts=out[:,:5].tolist())


def main():
    t = process_time()
    d = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,d['pins'])}
    profiles = kernels()
    sets = {}
    with fork.runtime() as test:
        for name in source.play.GROUPS:
            items = [r for r in json.loads(source.DATA.read_text())['rows'] if 'params' in r and r['history']==name]
            assert len(items)==31 and all(r['seed'] not in d['training'] for r in items)
            rows = [probe(test,r,profiles[r['seed']],d['trained']) for r in items]
            s = train.base.screen.statistics(rows)
            sets[name] = dict(rows=rows,stats=s)
            print(name,{k:v for k,v in s.items() if k not in ('costs','rises')})
            print(np.round(s['costs'],2))
    out = dict(order=ORDER,sets=sets,cpu=process_time()-t,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    main()

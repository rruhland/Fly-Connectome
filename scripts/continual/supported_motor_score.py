"""CL1361. Verify actual pitch commands, range overlap and physical outcomes."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import supported_motor as fit
from .supported_motor import parent,study,ROOT
from .command_overlap import replay

MODES = ('original','limited','practice','removed')


def measure(test,r,w,region):
    offset = np.asarray(r['params'][110:115])
    args = (.55,r['time'],r['update'])
    limited = fit.actions(region)(r,w,*args)
    nonlimited = parent.prior.act(r,w,*args)
    u = np.stack([nonlimited[0],*limited,nonlimited[1]])
    start = np.broadcast_to(offset,(4,1,5))
    v = np.diff(u,axis=1,prepend=start)
    assert abs(v).max()<=8 and abs(u).max()<=34 and abs(u-offset).max()<=34
    rough = np.diff(v[:,:21,1:4],axis=1,prepend=np.zeros((4,1,3)))
    filtered = u.copy()
    violations = []
    for a,b in zip(filtered,u,strict=True):
        pitch = b[:,1:4]-offset[1:4]
        movement = study.windows(pitch)[0]
        violations.append(int(((movement<region[0])|(movement>region[1])).any(axis=1).sum()))
        a[:,1:4] = offset[1:4]+study.saturate(pitch,region)
    assert violations[1:3]==[0,0]
    np.testing.assert_array_equal(filtered[1:3],u[1:3])
    d = dict(seed=r['seed'],offer=r['offer'],level=r['level'],violations=violations,
             rough=(rough**2).mean(axis=(1,2)).tolist())
    for key,branch in [('actual',u),('full',filtered),('half',.5*(filtered+u))]:
        hit = test(r['params'],branch)
        win = np.cumprod((hit[:,1:4,0]>.05)&(hit[:,1:4,1]>=.045),axis=1)
        d[key] = win.sum(axis=1).tolist()
    return d


def summary(rows):
    d = study.summarize([dict(r,affected=np.asarray(r['violations'])>0) for r in rows])
    wins = np.array([r['actual'] for r in rows])
    d.update(n=len(rows),violations=np.sum([r['violations'] for r in rows],axis=0).tolist(),
             rough=np.mean([r['rough'] for r in rows],axis=0).tolist(),
             gains=np.maximum(wins-wins[:,:1],0).sum(axis=0).tolist(),
             losses=np.maximum(wins[:,:1]-wins,0).sum(axis=0).tolist())
    return d


def main():
    start = process_time()
    training = json.loads(fit.MODEL.read_text())
    ref = json.loads(fit.SOURCE.read_text())
    files = {Path(__file__),fit.MODEL,*map(Path,training['pins']),*map(Path,ref['pins'])}
    region = fit.bounds()
    w = np.array([json.loads(parent.MODEL.read_text())['motor']['one'],training['fit']['w']])
    groups = {k:[] for k in replay.PANELS}
    with replay.newer.fork.runtime() as test:
        for name,r,_ in replay.packets(files):
            assert r['seed'] not in training['training']
            row = measure(test,r,w,region)
            saved = ref['groups'][name][len(groups[name])]
            assert row['seed']==saved['seed']
            assert all(row[k][0]==saved[k][2] for k in ('actual','half','full'))
            groups[name].append(row)
    rows = sum(groups.values(),[])
    stats = {k:summary(z) for k,z in dict(groups,all=rows,first=[r for r in rows if not r['offer']],
             weak=[r for r in rows if r['level']<.60],switched=[r for r in groups['change'] if 3<=r['offer']<6]).items()}
    for k,s in stats.items():
        print(k,s['actual']['hits'],s['actual']['pairs'],s['violations'],np.round(s['rough'],2),s['gains'],s['losses'])
    d = dict(groups=groups,stats=stats,modes=MODES,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

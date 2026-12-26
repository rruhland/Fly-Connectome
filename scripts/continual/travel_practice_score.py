"""CL1365. Is specialization justified on any physical branch?"""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import travel_practice as study, residual_motion_score as ref

ROOT = study.ROOT
PLANTS = dict(normal=(0.,0),limited=(1.,0),mid=(.5,0),rising=(1.,1))


def evaluate(test,r,w):
    p = np.array(r['params'])
    commands = study.parent.prior.act(r,w,.55,r['time'],r['update'])
    prev = np.broadcast_to(p[110:115],(len(w),1,5))
    change = np.diff(commands,axis=1,prepend=prev)
    assert np.max(abs(change))<=8 and np.max(abs(commands))<=34 and np.max(abs(commands-prev))<=34
    rough = np.diff(change[:,:21,1:4],axis=1,prepend=np.zeros_like(prev[:,:,1:4]))
    d = dict(seed=r['seed'],offer=r['offer'],level=r['level'],rough=(rough**2).mean(axis=(1,2)).tolist())
    for name,(amount,direction) in PLANTS.items():
        u = study.internal(commands,p[111],amount,direction)
        hits = test(p,u)
        winners = np.cumprod((hits[:,1:4,0]>.05)&(hits[:,1:4,1]>=.045),axis=1)
        d[name] = dict(hits=hits[:,:4].tolist(),runs=winners.sum(axis=1).tolist())
    return d


def summary(rows):
    d = dict(n=len(rows),rough=np.mean([r['rough'] for r in rows],axis=0).tolist())
    for name in PLANTS:
        win = np.array([r[name]['runs'] for r in rows])
        d[name] = dict(total=win.sum(axis=0).tolist(),pairs=(win>=2).sum(axis=0).tolist(),
                       gains=np.maximum(win-win[:,:1],0).sum(axis=0).tolist(),
                       losses=np.maximum(win[:,:1]-win,0).sum(axis=0).tolist())
    return d


def main():
    start = process_time()
    branch = study.previous.ROOT/'results.json'
    old = json.loads(branch.read_text())
    model = json.loads(study.MODEL.read_text())
    files = {Path(__file__),study.MODEL,branch,*map(Path,old['pins']),*map(Path,model['pins'])}
    w = np.array([v['w'] for v in model['models'].values()])
    groups = {k:[] for k in ref.PANELS}
    with ref.newer.fork.runtime() as test:
        for name,r,_ in ref.packets(files):
            assert r['seed'] not in model['training']
            row = evaluate(test,r,w)
            z = old['groups'][name][len(groups[name])]
            assert row['seed']==z['seed']
            assert [row['normal']['runs'][j] for j in (0,3)]==[z['actual'][j] for j in (0,3)]
            groups[name].append(row)
    rows = sum(groups.values(),[])
    stats = {k:summary(v) for k,v in dict(groups,all=rows,weak=[r for r in rows if r['level']<.6],
              first=[r for r in rows if not r['offer']]).items()}
    for k,s in stats.items():
        print(k,{n:(s[n]['total'],s[n]['pairs']) for n in PLANTS})
    d = dict(modes=list(model['models']),stats=stats,groups=groups,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

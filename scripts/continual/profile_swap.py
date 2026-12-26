"""CL1401. Cross previous arm experiences on the same physical start."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import pitch_space as latest, motion_window as earlier, gradual_drive as motor
from .gradual_drive import fit, timing, fork, model

ROOT = Path('artifacts/cl1401_profile_swap')
ORDER = ('previous','current','initial','rotated')


def evaluate(test,r,old,new,key,w):
    prior = latest.play.local
    start = prior.state(prior.arm.Profile())
    profiles = [old['response'],new['response'],start,np.roll(new['response'],1)]
    actions = []
    for a in profiles:
        row = dict(r,response=a)
        u = timing.play(row)
        v = motor.drive(w,row,u,fit.prepare(row,u))[0]
        actions.extend([u,v])
    u = np.array(actions)
    np.testing.assert_array_equal(u[0 if key=='old' else 3],r['commands'][0],err_msg=str(r['seed']))
    assert abs(u).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    out = test(r['params'],u)
    h = model.base.power(out)
    return dict(seed=r['seed'],history=r['history'],source=key,offer=r['offer'],runs=h.reshape(4,2).tolist(),
                rise=(out[:,1:4,1]*1000).reshape(4,2,3).tolist(),
                same=(u==u[0 if key=='old' else 3]).all(axis=(1,2)).reshape(4,2).tolist(),
                origin=r['params'][111:114],profiles=np.asarray(profiles).tolist())


def main():
    start = process_time()
    src = latest.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    old = {r['seed']:r for r in json.loads(earlier.DATA.read_text())['rows'] if r['mode']=='local'}
    w = np.array(json.loads(motor.MODEL.read_text())['w'])[None]
    groups = {}
    rows = []
    with fork.runtime() as test:
        for new in json.loads(latest.DATA.read_text())['rows']:
            prev = old[new['seed']]
            assert ('params' in prev)==('params' in new)
            if 'params' in new:
                for key,r in [('old',prev),('new',new)]:
                    rows.append(evaluate(test,r,prev,new,key,w))
    for h in latest.play.GROUPS:
        for k in ('old','new'):
            group = [r for r in rows if r['history']==h and r['source']==k]
            hits = np.array([r['runs'] for r in group])
            original = hits[:,int(k=='new'),int(k=='new')]
            stats = dict(hits=hits.sum(0).tolist(),better=(hits>original[:,None,None]).sum(0).tolist(),
                         worse=(hits<original[:,None,None]).sum(0).tolist(),
                         swaps=[r['seed'] for r,v in zip(group,hits) if any(v[0]!=v[1])])
            groups[h+'_'+k] = stats
            print(h,k,stats)
    result = dict(order=ORDER,motor=['original','follow'],rows=rows,groups=groups,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()

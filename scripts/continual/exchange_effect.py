"""CL1338. Conditional effects of grip, spin, arm change and response knowledge."""
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from .exchange_start import ROOT,DATA,fork,run
from . import lift_choice_fit as fit

MODES = ('original','held','exact','crossed')


def regrip(p,angle):
    # Preserve the wrist pose and the flex displacement along the normal.
    q = p.copy()
    n = p[121:124]
    y = np.arcsin(n[1])+angle-p[108]
    q[108] = angle
    q[121:124] = [np.cos(y)*n[0]/np.hypot(n[0],n[2]),np.sin(y),np.cos(y)*n[2]/np.hypot(n[0],n[2])]
    q[124:127] += (q[121:124]-n)*(p[126]-p[127])/n[2]
    return q


def swap_source():
    # Keep the actual held joint angles. Exchange only the effect of every
    # increment from the cut onward. Shoulder and elbow have different gains.
    code = fork.source()
    old = 'const double* w=s.gains[i-1];\n            double b=0,a=0,old=0;'
    new = '''const double* w=s.gains[i==3?2:2-i];
            double b=s.origin[i]*(s.gains[i-1][8]-w[8]),a=b,old=0;'''
    assert code.count(old)==1
    return code.replace(old,new)


def issue(r,model):
    p = np.array(r['params'])
    gains = p[31:58].reshape(3,9)
    exact = .96*gains[:,1]+.04*gains[:,2]
    u = np.array(r['commands'][0])
    bank = [u]
    with patch.object(fit.fit,'change',fit.make(model['motor'])):
        for body in (np.array(r['initial']),exact,exact[[1,0,2]]):
            cmd = fit.fit.act(r,np.array(model['w'])[None],.55,r['time'],r['update'],body)[0]
            bank.append(cmd)
    np.testing.assert_array_equal(u[:r['ticks']],bank[1][:r['ticks']],err_msg=str(r['seed']))
    return np.stack(bank)


def count(h):
    win = np.cumprod((h[:,1:3,0]>.05)&(h[:,1:3,1]>=.045),axis=1)
    return dict(runs=win.sum(axis=1).tolist(),hits=h[:,:3].tolist())


def branch(r,model,tests):
    p = np.array(r['params'])
    cmds = issue(r,model)
    d = dict(seed=r['seed'],level=r['level'],offer=r['offer'],cases={})
    h = tests[0](p,cmds)
    np.testing.assert_allclose(h[0,h[0,:,3]>0],r['checks'][0],rtol=0,atol=1.e-7)
    d.update(count(h))
    if 3<=r['offer']<6:
        for arm,grip,spin in product([0,1],repeat=3):
            q = regrip(p,np.radians(run.ANGLES[r['group']][0])) if grip else p.copy()
            if spin and r['group'] in (1,3):
                q[138] *= -1
            key = ''.join(k for k,v in zip('AGS',(arm,grip,spin)) if v) or 'same'
            d['cases'][key] = count(tests[arm](q,cmds[:1]))
    return d


def main():
    start = process_time()
    data,model = [json.loads(p.read_text()) for p in (DATA,fit.MODEL)]
    with ExitStack() as stack:
        tests = [stack.enter_context(fork.runtime())]
        code = swap_source()
        with patch.object(fork,'source',lambda:code):
            tests.append(stack.enter_context(fork.runtime()))
        rows = [branch(r,model,tests) for r in data['rows'] if 'params' in r]
    stats = {}
    print(MODES)
    for k,ids in dict(all=range(8),early=range(3),changed=range(3,6),restored=range(6,8)).items():
        z = [r for r in rows if r['offer'] in ids]
        n = np.array([r['runs'] for r in z])
        a = np.array([r['hits'] for r in z])
        stats[k] = dict(hits=n.sum(axis=0).tolist(),pairs=(n==2).sum(axis=0).tolist(),
                        third=(a[:,:,2,3]>0).sum(axis=0).tolist(),
                        gains=np.maximum(0,n-n[:,1:2]).sum(axis=0).tolist(),
                        losses=np.maximum(0,n[:,1:2]-n).sum(axis=0).tolist())
        print(k,stats[k])
    for k in next(r['cases'] for r in rows if r['cases']):
        z = [r['cases'][k] for r in rows if r['cases']]
        n = np.array([r['runs'][0] for r in z])
        h = np.array([r['hits'][0] for r in z])
        stats[k] = dict(hits=int(n.sum()),pairs=int((n==2).sum()),second=int((h[:,1,3]>0).sum()),
                        third=int((h[:,2,3]>0).sum()),rise=float(h[:,1,1].mean()))
        print(k,stats[k])
    files = {Path(__file__),DATA,fit.MODEL,*map(Path,data['pins']),*map(Path,model['pins'])}
    d = dict(rows=rows,stats=stats,modes=MODES,cpu=process_time()-start,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

"""CL1320. Isolate sensitivity to spin and attachment in the sliding simulation."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import momentum_data as src,desk_coverage as coverage

ROOT = Path('artifacts/cl1320_drift_authority')
fork = src.slide.fork


def tilt(params,delta):
    """Apply local tilt also at the beginning of the very first substep."""
    p = np.array(params,float)
    a = np.deg2rad(delta)
    p[108] += a
    x,y,z = n = p[121:124].copy()
    h = np.hypot(x,z)
    new = np.cos(a)*n+np.sin(a)*np.array([-y*x/h,h,-y*z/h])
    # CL1277 stores the modal mixture at the end of preparation.
    p[121:124] = new
    p[124:127] += (new-n)*(p[130]*p[131]+p[135]*p[136])
    return p


def revise(measure):
    if not measure or measure['interval_ms']<=0:
        return 0.
    speed = 20*measure['drift_r']/measure['interval_ms']
    return float(np.clip(-np.rad2deg(speed/3.),-3.,3.))


def run(row,motion,test,speed):
    u = np.array(row['commands'][:1])
    result = {}
    def simulate(name,p):
        out = test(p,u)[0]
        v = speed(p,u)[0]
        np.testing.assert_array_equal(out[:,1:],v[:,1:])
        assert out[0,3]>0
        paid = (out[1:,0]>.05)&(out[1:,1]>=.045)
        result[name] = dict(vy=v[0,0],second=int(out[1,3]>0),third=int(out[2,3]>0),
                            run=int(np.cumprod(paid).sum()),radius=out[1,2] if out[1,3]>0 else None)
        return out
    params = np.array(row['params'])
    base = simulate('original',params)
    np.testing.assert_allclose(base[base[:,3]>0],row['checks'][0],atol=1.e-7,rtol=0)
    assert abs(result['original']['vy']-motion['contact'])<1.e-7
    for name,delta in [('minus',-3),('plus',3),('previous',motion['last']),
                       ('reverse',-motion['last']),('current',motion['now'])]:
        simulate(name,tilt(params,delta))
    for name,m in [('still',0),('opposite',-1)]:
        p = params.copy()
        p[-4:-1] *= m
        simulate(name,p)
    p = params.copy()
    p[-1] = 0.
    simulate('no_friction',p)
    for d in range(-2,3):
        simulate(str(d),tilt(params,d))
    assert result['0']==result['original']
    return result


def summarize(rows):
    data = {}
    for name in rows[0]['out']:
        seq = [r['out'][name] for r in rows]
        d = [a['vy']-r['out']['original']['vy'] for r,a in zip(rows,seq)]
        data[name] = dict(abs_vy=float(np.mean([abs(a['vy']) for a in seq])),
                          changed=float(np.median(np.abs(d))),up=sum(int(v>0) for v in d),
                          second=sum(a['second'] for a in seq),third=sum(a['third'] for a in seq),
                          powered=sum(int(a['run']>0) for a in seq),pair=sum(int(a['run']>1) for a in seq),
                          hits=sum(a['run'] for a in seq))
    return data


def main():
    start = process_time()
    histories = json.loads(src.DATA.read_text())['rows']
    rows = []
    source = fork.source().replace('hit[0]=lift;','hit[0]=v[1];')
    assert source.count('hit[0]=v[1];')==1
    from unittest.mock import patch
    with fork.runtime() as test,patch.object(fork,'source',lambda:source),fork.runtime() as speed:
        for g in range(4):
            last = 0.
            raw = src.slide.run.play.sim.play.read(src.slide.run.path(g))[:8]
            for row,r in zip(histories[8*g:8*g+8],raw,strict=True):
                assert row['seed']==r['seed']
                if 'params' not in row:
                    last = 0.
                    continue
                pair = coverage.lens.sim_landmarks(r['detections'])
                a = dict(seed=r['seed'],group=g,last=last,now=revise(pair),pair=pair,
                         contact=r['contacts'][0]['outgoing'][1])
                a['out'] = run(row,a,test,speed)
                rows.append(a)
                last = a['now']
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    real = {k:coverage.lens.landmarks(x) for k,x in coverage.physical(raw).items()}
    stats = summarize(rows)
    rooms = [summarize([r for r in rows if r['group']==g]) for g in range(4)]
    grid = ('minus','-2','-1','0','1','2','plus')
    best = [max(r['out'][k]['run'] for k in grid) for r in rows]
    print('hindsight',sum(best),sum(v>=1 for v in best),sum(v>=2 for v in best))
    print([revise(v) for v in real.values()])
    for k,v in stats.items():
        print(k,v)
    for g in rooms:
        print([(round(g[k]['abs_vy'],4),g[k]['hits']) for k in ('original','previous','reverse','current')])
    files = {Path(__file__),src.DATA,Path(coverage.__file__),Path(coverage.lens.__file__),ROOT/'PROTOCOL.md',
             *map(Path,json.loads(src.DATA.read_text())['pins'])}
    d = dict(rows=rows,stats=stats,rooms=rooms,source=coverage.lens.DESK,digest=sha256(raw).hexdigest(),
             real=real,best=best,cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
             sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

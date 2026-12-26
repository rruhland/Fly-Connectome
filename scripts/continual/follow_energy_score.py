"""CL1334. Conditional effect of changing the pitch readout on saved starts."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import follow_energy as fit, momentum_data as older, lift_exit_start as newer

MODES = ('original','one','pair','prior','swap','fixed')


def trial(test,r,trace,weights):
    p = np.array(r['params'])
    a = np.array(r['response'])
    if a.ndim==2:
        a = a[:,:3].sum(axis=1)
    r['incoming'] = trace[r.get('lock',0)]['opening']['rise']/r['ratio']
    update = next(((j,30*t['effect']['request']['time']-15-p[107],t['effect']['ratio'])
                   for j,t in enumerate(trace) if t['effect']['n']==1 and t['effect']['request']
                   and t['effect']['ratio'] is not None),None)
    u = r['commands'][:1]
    for k in MODES[1:]:
        prior = .55 if k=='fixed' else r['ratio']
        time = r['h']+60*r['incoming']*(prior-r['ratio'])/fit.G
        body = a[[1,0,2]] if k=='swap' else a
        w = np.array(weights['one' if k=='one' else 'pair'])[None]
        u.append(fit.act(r,w,prior,time,None if k=='prior' else update,body)[0])
    u = np.array(u)
    v = np.diff(u,axis=1,prepend=np.broadcast_to(p[110:115],(len(u),1,5)))
    assert abs(v).max()<=8 and abs(u).max()<=34 and abs(u-p[110:115]).max()<=34
    hit = test(p,u)
    np.testing.assert_allclose(hit[0,hit[0,:,3]>0],r['checks'][0],rtol=0,atol=1.e-7)
    win = np.cumprod((hit[:,1:3,0]>.05)&(hit[:,1:3,1]>=.045),axis=1)
    return dict(seed=r['seed'],level=r['level'],update=update,hits=hit[:,:3].tolist(),
                runs=win.sum(axis=1).tolist())


def main():
    start = process_time()
    model = json.loads(fit.MODEL.read_text())
    files = {Path(__file__),fit.MODEL,*map(Path,model['pins'])}
    groups,stats = {},{}
    with newer.fork.runtime() as test:
        for module,run in ((older,older.slide.run),(newer,newer.run)):
            d = json.loads(module.DATA.read_text())
            files.update({module.DATA,*map(Path,d['pins'])})
            name = run.ROOT.name
            groups[name] = []
            for g in range(4):
                files.add(run.path(g))
                raw = [r for r in run.play.sim.play.read(run.path(g)) if r['role']=='online' and r['offer']<8]
                for r,t in zip(d['rows'][8*g:8*g+8],raw,strict=True):
                    assert r['seed']==t['seed'] and r['seed'] not in model['training']
                    if 'params' in r:
                        groups[name].append(trial(test,r,t['trace'][r['cut']:][:r['length']],model['best']))
            for level in run.LEVEL:
                rows = [r for r in groups[name] if r['level']==level]
                n = np.array([r['runs'] for r in rows])
                a = np.array([r['hits'] for r in rows])
                stats[str(level)] = dict(n=len(rows),wins=(n>=1).sum(axis=0).tolist(),
                    pairs=(n==2).sum(axis=0).tolist(),total=n.sum(axis=0).tolist(),
                    third=(a[:,:,2,3]>0).sum(axis=0).tolist(),rise=a[:,:,2,1].mean(axis=0).tolist())
                print(level,MODES,stats[str(level)])
    d = dict(groups=groups,modes=MODES,stats=stats,cpu=process_time()-start,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (fit.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()

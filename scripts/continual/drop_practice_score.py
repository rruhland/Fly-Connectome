"""CL1345. Matched action edits with the recorded camera revision and actuator response."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drop_practice as train, lift_choice_fit as old
from .follow_energy_score import older,newer,fit


def compare(test,r,tape,models):
    p = np.array(r['params'])
    r['incoming'] = tape[r.get('lock',0)]['opening']['rise']/r['ratio']
    update = next(((j,30*t['effect']['request']['time']-15-p[107],t['effect']['ratio'])
                   for j,t in enumerate(tape) if t['effect']['n']==1 and t['effect']['request']
                   and t['effect']['ratio'] is not None),None)
    time = r['h']+60*r['incoming']*(.55-r['ratio'])/fit.G
    cmds = [r['commands'][0]]
    for m in models:
        with patch.object(fit,'change',old.make(m['motor'])):
            cmds.append(fit.act(r,np.array([m['w']]),.55,time,update)[0])
    u = np.array(cmds)
    v = np.diff(u,axis=1,prepend=np.broadcast_to(p[110:115],(len(u),1,5)))
    assert abs(v).max()<=8 and abs(u).max()<=34 and abs(u-p[110:115]).max()<=34
    hit = test(p,u)
    np.testing.assert_allclose(hit[0,hit[0,:,3]>0],r['checks'][0],rtol=0,atol=1.e-7)
    win = np.cumprod((hit[:,1:3,0]>.05)&(hit[:,1:3,1]>=.045),axis=1)
    return dict(seed=r['seed'],level=r['level'],update=update,hits=hit[:,:3].tolist(),runs=win.sum(axis=1).tolist())


def main():
    start = process_time()
    models = [json.loads(p.read_text()) for p in (old.MODEL,train.MODEL)]
    files = {Path(__file__),old.MODEL,train.MODEL,*(Path(p) for m in models for p in m['pins'])}
    rows,stats = [],{}
    with newer.fork.runtime() as test:
        for module,run in ((older,older.slide.run),(newer,newer.run)):
            d = json.loads(module.DATA.read_text())
            files.update({module.DATA,*map(Path,d['pins'])})
            for g in range(4):
                files.add(run.path(g))
                raw = [r for r in run.play.sim.play.read(run.path(g)) if r['role']=='online' and r['offer']<8]
                for r,t in zip(d['rows'][8*g:8*g+8],raw,strict=True):
                    assert r['seed']==t['seed'] and r['seed'] not in models[1]['training']
                    if 'params' in r:
                        rows.append(compare(test,r,t['trace'][r['cut']:][:r['length']],models))
            for level in run.LEVEL:
                block = [r for r in rows if r['level']==level]
                n = np.array([r['runs'] for r in block])
                stats[str(level)] = dict(n=len(block),wins=(n>=1).sum(axis=0).tolist(),pairs=(n==2).sum(axis=0).tolist(),
                    gains=int(np.maximum(0,n[:,2]-n[:,1]).sum()),losses=int(np.maximum(0,n[:,1]-n[:,2]).sum()),
                    retained=int(((n[:,2]==2)&(n[:,1]==2)).sum()))
    d = dict(rows=rows,stats=stats,cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (train.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,d['cpu'])


if __name__=='__main__':
    main()

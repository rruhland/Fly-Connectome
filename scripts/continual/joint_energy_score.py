"""CL1329. A conditional transfer screen with independent response associations."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import joint_energy as motor, desk_motion, sliding_fit

MODES = ('online','crossed','pooled','fixed','old','mixed')


def baseline(r,ratio,mixed):
    o = np.asarray(r['params'][111:114])
    u = np.array(r['commands'][0])
    pos = np.zeros(3)
    v = pos.copy()
    time = r['h']+60*r['incoming']*(ratio-r['ratio'])/motor.G
    w = np.asarray(desk_motion.run.weights())
    for i in range(r['length']):
        if time-i<-.5:
            break
        x = sliding_fit.features(time-i,ratio,pos[None],v[None])[0]
        d = np.clip(np.floor(x@w+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        p = np.clip(pos+d,-34,34)
        if mixed:
            b = np.clip(u[i,1:4]-o,pos-8,pos+8)
            p = np.floor(b+sliding_fit.mix(ratio)*(p-b)+.5)
        y = np.clip(o+p,-34,34)-o
        v,pos = y-pos,y
        u[i,1:4] = y+o
    u[i+int(time-i>=-.5):,1:4] = pos+o
    return u


def trial(test,r,w,e,prior):
    u = np.stack([motor.act(r,w,prior,mode=k)[0] if k not in ('old','mixed')
                  else baseline(r,prior,k=='mixed') for k in MODES])
    o = np.array(r['params'][110:115])
    v = np.diff(u,axis=1,prepend=np.broadcast_to(o,(len(u),1,5)))
    assert abs(v).max()<=8 and abs(u-o).max()<=34 and abs(u).max()<=34
    y,hits,ok = motor.reward(test,r,u,e)
    return dict(seed=r['seed'],level=e,prior=prior,score=y.tolist(),hits=hits.tolist(),wins=ok.tolist())


def main():
    start = process_time()
    policy = json.loads(motor.MODEL.read_text())
    d = json.loads(desk_motion.DATA.read_text())
    results = []
    with motor.data.fork.runtime() as test:
        for r in d['rows']:
            assert r['seed'] not in policy['training']
            r['incoming'] = -r['effects'][0]['request']['incoming']
            for level in (.54,.61):
                for prior in (.54,.61):
                    results.append(trial(test,r,np.array(policy['w'])[None],level,prior))
    stats = {}
    print(MODES)
    for key in ('all','repeat','switch','low','high'):
        rows = [r for r in results if key=='all' or key==('repeat' if r['level']==r['prior'] else 'switch')
                or key==('low' if r['level']==.54 else 'high')]
        wins = np.array([r['wins'] for r in rows])
        rise = np.array([r['hits'] for r in rows])[:,:,1]
        stats[key] = dict(n=len(rows),success=wins.sum(axis=0).tolist(),rise=rise.mean(axis=0).tolist(),
                          gains=(wins[:,:1]&~wins).sum(axis=0).tolist(),loss=(~wins[:,:1]&wins).sum(axis=0).tolist())
        print(key,stats[key]['success'],np.round(1000*rise.mean(axis=0),1))
    files = {Path(__file__),Path(sliding_fit.__file__),motor.MODEL,desk_motion.DATA,
             *map(Path,policy['pins']),*map(Path,d['pins'])}
    out = dict(rows=results,modes=MODES,stats=stats,cpu=process_time()-start,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (motor.ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    main()

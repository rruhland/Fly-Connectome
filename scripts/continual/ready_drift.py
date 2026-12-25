"""CL1030. Evaluate delay observations during previously requested returns."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import changing_clock as run, recalled_lesson as previous, desk_marks
from .changing_clock import model,sim,play
from .camera_carry_score import load,score

ROOT = Path('artifacts/cl1030_ready_drift')


def capture(w,sensor,seed):
    stream = sim.play.desk.optics.Stream(w.rig,sensor,False,seed+330000)
    frames = []
    for j in range(-51,-15):
        stamp = (j-.1)/30
        assert max(stream.sensor.exposure(stamp))<=stamp<w.times[-1]
        image = stream.image(stamp,lambda t:replace(w.sample(t),ball=None,fingers=None))
        stream.index += 1
        center,shape = desk_marks.black_face(image)
        if shape is not None:
            frames.append([stamp,[*center,float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))]])
    return frames


def predict(q,frames,taps,age):
    t = np.arange(-55,-15)/30
    z = np.array(q)@model.lever.LEVER
    travel = float(np.ptp(z))
    learned = rigid = age
    if travel>=5:
        # Last mark arrives during the final command. Extrapolate neither
        # movement nor a future encoder. The youngest supported age is 15 ms.
        assert not frames or frames[-1][0]-.015<=t[-1]
        pred = model.read((t,z,frames),age,taps,[taps])
        learned,rigid = [max(20,min(pred[k],80)) for k in ('learned','rigid')]
    return dict(learned=learned,rigid=rigid,carry=age,travel=travel)


def session(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    rows = [r for r in sim.play.read(run.path(g)) if r['role']=='adapt']
    commands = [t for r in rows for t in previous.chain(r)]
    header = dict(pause=True,commands=[t['issued'] for t in commands],sign=rows[0]['sign'],
                  mechanics=play.job.run.alternate(g))
    with sim.play.engine(play.SCRIPT) as engine:
        tape = engine(header,None)['warm']
    assert all(a['issued']==b['issued'] and a['measured']==b['measured']
               for a,b in zip(tape,commands,strict=True))
    tape = iter(tape)
    last = None
    anchor = rows[0]['delay_ms']
    obs = model.observe(rows[0]['trace'],0,2.,0.)
    assert np.ptp(obs[1])>=5
    taps = model.learn(obs,anchor)
    parts = []
    for r,item in zip(rows,run.offers(g),strict=True):
        (key,level,angle,j),place,wrist,offset = item
        with (play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level),
              run.sensor_shift(run.SHIFTS[j]*(-1)**g)):
            rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
            w = sim.play.desk.World(rig,key['seed'],'drop')
            w.kind = 'empty'
            i = -55-len(r['warm'])
            if last is None:
                w.times[0] = i/30
            else:
                play.transfer(last,w,i/30)
            for k in range(i,-15):
                w.advance(k,next(tape)['steps'])
            if j:
                q = [v['encoder'][1:4] for v in r['idle']+r['prefix']['prep']]
                frames = capture(w,sensor,key['seed'])
                out = predict(q,frames,taps,r['delay_ms'])
                parts.append(dict(g=g,j=j,seed=r['seed'],q=q,frames=frames,taps=taps.tolist(),
                                  initial=anchor,**out))
            for k in range(-15,60):
                w.advance(k,next(tape)['steps'])
            last = w
    assert next(tape,None) is None
    return parts,process_time()-begin


def grade(data):
    def scores(rows):
        return dict(n=len(rows),**{k:mean(abs(r[k]-r['actual']) for r in rows) if rows else None
                            for k in ('learned','carry','initial','rigid')})
    a = [r for r in data if r['j']<12]
    changed = [r for r in a if r['change']]
    parts = dict(all=scores(a),changed=scores(changed),same=scores([r for r in a if not r['change']]),
                 moving=scores([r for r in changed if r['travel']>=5]),
                 still=scores([r for r in changed if r['travel']<5]),
                 held=scores([r for r in data if r['j']==12]))
    omit = [scores([r for r in a if r['g']!=g]) for g in range(4)]
    x,y = parts['all'],parts['same']
    checks = dict(improves=all(v['learned']<v['carry'] for v in [x,parts['changed'],*omit]),
                  transfer=x['learned']<x['rigid'],same=y['learned']<=y['carry']+1)
    return dict(parts=parts,omit=omit,checks=checks)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(previous.__file__),Path(desk_marks.__file__)}
    old = load(run.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    with ProcessPoolExecutor(4) as pool:
        rows,cpu = zip(*pool.map(session,range(4)))
    data = []
    for r,v in zip(sum(rows,[]),[v for v in old['ages']['adapt'] if v['j']],strict=True):
        assert (r['seed'],r['carry'])==(v['seed'],v['age'])
        data.append(dict(r,actual=v['actual'],change=v['change']))
    result = dict(data=data,**grade(data),cpu=sum(cpu)+process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['parts'],result['checks'],result['cpu'])


if __name__=='__main__':
    main()

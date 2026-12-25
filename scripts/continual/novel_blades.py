"""CL1050. Cross response spectra and reconstruct or forecast held motion."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

import numpy as np
from . import empty_response as prior,mode_play as motor
from .empty_response import hold,base,fit,sim,score,load,clock

ROOT = Path('artifacts/cl1050_novel_blades')
BLADES = dict(rigid=[],slow=[(11.5,2.2,.65)],fast=[(27.,7.,.65)],
              mixed=[(13.,2.7,.4),(37.,5.,.33)])
scene = clock.prior.scene


class Tool:
    def __init__(self,kind):
        self.modes = [(sim.play.desk.optics.Flex(w,d),gain) for w,d,gain in BLADES[kind]]

    def advance(self,dt,speed):
        return sum(gain*mode.advance(dt,speed) for mode,gain in self.modes)


def calibration(g,world,q,seed,angle,offset,sensor):
    from .desk_marks import black_face
    rig = world.rig
    rot = scene.unseen_mount.rotation(angle)
    def frame(t):
        f = world.sample(t)
        return replace(f,base=f.base+f.rotation@offset,rotation=f.rotation@rot,ball=None,fingers=None)
    rng = np.random.default_rng(105000+g)
    shutter = rng.uniform(.016,.041)
    age = rng.uniform(.031,.069)
    stream = scene.camera.Stream(rig,replace(sensor,shutter=shutter),False,seed)
    stream.background = scene.scene_vertical.wall(rig.table(),seed)
    frames = []
    stamp = .11+rng.uniform(0,.032)
    while stamp<(len(q)-1)/30:
        stream.sensor = replace(stream.sensor,age=age+rng.uniform(-4.,4.)*.001)
        image = stream.image(stamp,frame)
        stream.index += 1
        center,shape = black_face(image)
        if shape is not None:
            frames.append([stamp,*map(float,center)])
        stamp += .048 if rng.random()<.1 else .032
    delay = clock.prior.infer(clock.coordinates(q),frames)
    return dict(delay=delay,age=age*1000,shutter=shutter*1000,frames=frames,
                model=prior.identify(q,frames,delay))


def tape(rows,g):
    commands,cuts,starts = [],[],[]
    for r in rows:
        commands.extend(hold.old.chain(r))
        starts.append(len(commands)-len(r['trace']))
        cuts.extend(starts[-1]+i for i in sorted(hold.choices(r['trace'])))
    packet = dict(commands=[t['issued'] for t in commands],indices=cuts,sign=rows[0]['sign'],
                  alternate=base.play.job.run.alternate(g))
    data = json.loads(subprocess.check_output(['node',str(hold.SCRIPT)],input=json.dumps(packet)+'\n',text=True))
    assert data['measured']==[t['measured'] for t in commands]
    return data['steps'],dict(zip(cuts,data['holds'],strict=True)),starts


def test_motion(world,rows,steps,branches,starts,models,kind):
    # Reference heights relative to the rigid hand, in millimeters.
    others = [k for k in BLADES if k!=kind]
    kernels = {k:motor.kernel(p) for k,p in models.items()}
    bank = json.loads(hold.rates.FILTERS.read_text())
    taps = dict(local=kernels[kind],other=np.mean([kernels[k] for k in others],axis=0),
                bank=np.mean(bank,axis=0),rigid=[0.])
    actual = []
    pending = []
    for r,begin in zip(rows,starts,strict=True):
        trace = r['trace']
        marks = hold.choices(trace)
        correction = []
        for i in range(begin-40,begin+len(trace)):
            if i in branches:
                # Only the evaluator can branch the flexible dynamics.
                fork = sim.play.desk.World(world.rig,0,'empty')
                base.play.transfer(world,fork,i/30)
                fork.flex = deepcopy(world.flex)
                j = i-begin
                for k,substeps in enumerate(branches[i]):
                    fork.advance(i+k,substeps)
                v = hold.predict(trace[:j+1],{'fit_'+k:p for k,p in models.items()})
                h = trace[j]['readout']['h']
                speed = hold.velocity(fork,(i+h)/30)
                pending.append(dict(stage=marks[j],seed=r['seed'],actual=speed,
                                    local=v['fit_'+kind],other=mean(v['fit_'+k] for k in others),bank=v['bank'],rigid=v['rigid']))
            if i>=begin:
                f = world.frames[-1]
                correction.append(1000*f.flex*f.rotation[2,2])
            world.advance(i,steps[i])
        z = np.array([v['encoder'] for v in trace])@hold.rates.LEVER
        dz = np.diff(z,prepend=z[0])
        truth = np.diff(correction)*30
        def error(t):
            pred = 30*np.diff(np.convolve(dz,t)[:len(z)])
            return float(np.mean(abs(pred-truth)))
        actual.append(dict(seed=r['seed'],**{k:error(v) for k,v in taps.items()}))
    return dict(reconstruction=actual,pending=pending)


def session(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = [r for r in sim.play.read(base.path(g)) if r['role']=='startup'][:4]
    steps,branches,starts = tape(rows,g)
    q = [t['encoder'] for t in rows[0]['warm']]
    assert starts[0]==len(q)+40
    seed,rig,sensor,angle,offset = scene.configuration(105000+g,'wide' if g in (1,2) else 'shifted')
    worlds,info = {},{}
    for kind in BLADES:
        w = sim.play.desk.World(replace(rig,blade_gain=1.),seed,'empty')
        w.flex = Tool(kind)
        w.times[0] = 0.
        for i in range(len(q)):
            w.advance(i,steps[i])
        info[kind] = calibration(g,w,q,seed,angle,offset,sensor)
        worlds[kind] = w
    models = {k:v['model'] for k,v in info.items()}
    for kind,w in worlds.items():
        info[kind].update(test_motion(w,rows,steps,branches,starts,models,kind))
    return dict(g=g,q=q,info=info),process_time()-start


def summary(records):
    result = {}
    for stage in ('first','later','cue','confirmed'):
        if stage in ('first','later'):
            data = [d for r in records for j,d in enumerate(r['reconstruction']) if (j==0)==(stage=='first')]
        else:
            data = [dict(d,**{k:abs(d[k]-d['actual']) for k in ('local','bank','other','rigid')})
                    for r in records for d in r['pending'] if d['stage']==stage]
        result[stage] = dict(n=len(data),**{k:mean(d[k] for d in data) for k in ('local','bank','other','rigid')})
    return result


def grade(groups):
    scores = {k:summary([r['info'][k] for r in groups]) for k in BLADES}
    all_rows = summary([r['info'][k] for r in groups for k in BLADES])
    passed = all(v['local']<min(v[k] for k in ('bank','other','rigid')) for v in all_rows.values())
    for s in ('first','later'):
        passed &= sum(v[s]['local']<v[s]['bank'] for v in scores.values())>=3 and scores['rigid'][s]['local']<=20
    return dict(scores=scores,all=all_rows,passed=passed)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(scene.__file__),Path(scene.camera.__file__)}
    from . import desk_marks
    files.add(Path(desk_marks.__file__))
    ref = load(prior.ROOT/'results.json',files)
    files.update(map(Path,ref['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(session,range(4)))
    result = dict(grade(groups),groups=groups,cpu=sum(cpu)+process_time()-start,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['all'],result['passed'],result['cpu'])


if __name__=='__main__':
    main()

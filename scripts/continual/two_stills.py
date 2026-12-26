"""CL1422. Learn stationary calibration from both views before motion."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from . import as_placed as placed, wrist_prior as fit, frame_play as scene
from . import desk_marks, visual_level, camera_carry, unseen_mount
from .frame_play import play

ROOT = Path('artifacts/cl1422_two_stills')


def face(image):
    center,shape = desk_marks.black_face(image)
    if shape is not None:
        a = visual_level.ellipse(shape)
        if a is not None:
            return [*center,a,*np.sqrt(np.linalg.eigvalsh(shape))]


def still(world,sensor,seed):
    stream = scene.framing.optics.Stream(world.rig,sensor,False,seed+100000)
    samples = []
    for i in range(5):
        t = -1.508-(4-i)*.032
        assert min(sensor.exposure(t))>=world.times[0] and max(sensor.exposure(t))<=world.times[-1]
        sample = face(stream.image(t,lambda s:replace(world.sample(s),ball=None,fingers=None)))
        stream.index += 1
        if sample:
            samples.append(sample)
    return samples


def pose(samples):
    return np.median(samples,axis=0).tolist() if samples else None


def train(files,teacher):
    wanted = {r['seed']:r for r in teacher['training']}
    rows = []
    for n in fit.HISTORIES:
        for path in sorted(ROOT.parent.glob(f'cl{n}_*/part-*.json.gz')):
            files.add(path)
            r = fit.first(path)
            y = wanted.pop(r['seed'],None)
            if not y or not r['x']['views'] or any(r['x']['q'][0]):
                continue
            assert y['x']==r['x']['wrist'] and y['y']==r['estimate']
            external = pose(r['x']['views'][0])
            if external:
                rows.append(dict(seed=r['seed'],wrist=y['x'],external=external,y=y['y']))
    assert not wanted
    return rows


def models(rows):
    return {k:fit.fit([dict(x=r['wrist']+r['external'] if k=='both' else r[k],y=r['y']) for r in rows],n)
            for k,n in [('wrist',6),('external',5),('both',11)]}


def archived(files):
    for path in ('cl1412_steady_grip/repeat','cl1412_steady_grip/fresh','cl1414_fixed_handle/posterior'):
        for g in range(4):
            p = ROOT.parent/path/'local'/f'part-{g}.json.gz'
            files.add(p)
            r = fit.first(p)
            assert not any(r['x']['q'][0])
            yield dict(seed=r['seed'],angle=r['angle'],wrist=r['x']['wrist'],external=pose(r['x']['views'][0]))


def original(g,files):
    p = placed.ROOT/'vision/local'/f'part-{g}.json.gz'
    files.add(p)
    ref = fit.first(p)
    class Sampled(Exception):
        pass
    record = {}
    wrist = camera_carry.WRIST
    def read(world,sensor,seed):
        x = wrist(world,sensor,seed)
        assert x==ref['x']['wrist'] and ref['seed']==seed
        record.update(seed=seed,wrist=x,external=pose(still(world,sensor,seed)),angle=ref['angle'])
        raise Sampled
    with placed.condition('vision') as run,run.setup(g),patch.object(camera_carry,'WRIST',read), \
         patch.object(play.sim.play,'save',side_effect=AssertionError('No play output expected')):
        try:
            play.generate(g)
        except Sampled:
            return record
    raise AssertionError('Expected initial observation')


def random_room(i):
    seed = 142201+i
    rng = np.random.default_rng(seed+1422000)
    u = rng.uniform
    g = i%4
    key = dict(seed=seed,sign=(-1,1)[g%2],mode='slow' if g<2 else 'roll',flex=True,swap=False)
    angle,offset = u(-5,5),u(-1.2,1.2)
    y,z = play.pivot.fit.displacement(angle-offset,u(.08,.11))
    wrist = (int(rng.integers(4)),y+u(-.009,.009),z+u(-.007,.007),u(-2.8,2.8))
    roll,tilt = u(-9,9),u(-6,6)
    place = (int(rng.integers(4)),24220+i)
    # Tilt the blade and keep the lens attached to the gripper, as in play.
    with scene.camera_bump.roll_scene(roll),play.view(g,key,place,wrist,offset),unseen_mount.mount(angle,.67):
        rig,sensor = play.sim.motor.prior.rig_for(key['mode'],True)
        f = scene.framing.optics.Frame(None,np.zeros(3),unseen_mount.rotation(angle))
        world = SimpleNamespace(times=[-2.,-1.5],rig=scene.camera(rig,tilt),sample=lambda _:f)
        return dict(seed=seed,angle=angle,roll=roll,tilt=tilt,wrist=camera_carry.WRIST(world,sensor,seed),
                    external=pose(still(world,sensor,seed)))


def evaluate(samples,model):
    for r in samples:
        w,e = r['wrist'],r['external']
        x = dict(wrist=w,external=e,both=w+e if w and e else None,original=w)
        r['pred'] = {k:fit.estimate(m,x[k]) if x[k] else None for k,m in model.items()}
    usable = [r for r in samples if r['wrist'] and r['external']]
    errors = {}
    for k in model:
        err = np.array([abs(r['pred'][k]-r['angle']) for r in usable])
        errors[k] = dict(mae=float(err.mean()),tail=float(np.quantile(err,.90)),
                         sign=sum(r['pred'][k]*r['angle']>0 for r in usable)) if len(err) else None
    return dict(n=len(samples),paired=len(usable),wrist=sum(bool(r['wrist']) for r in samples),metrics=errors)


def main():
    cv2.setNumThreads(1)
    t = process_time()
    src = placed.learner.MODEL
    teacher = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,Path(placed.__file__),Path(placed.untouched.__file__),
             *map(Path,teacher['pins'])}
    rows = train(files,teacher)
    model = dict(original=teacher['models'][-1],**models(rows))
    print('train',len(rows),flush=True)
    tests = dict(archived=list(archived(files)),placed=[original(g,files) for g in range(4)],
                 independent=[random_room(i) for i in range(64)])
    assert not {r['seed'] for r in rows}.intersection(r['seed'] for v in tests.values() for r in v)
    stats = {k:evaluate(v,model) for k,v in tests.items()}
    gate = all(stats[k]['paired'] and stats[k]['metrics']['both']['mae']<
               min(stats[k]['metrics'][j]['mae'] for j in ('original','wrist')) for k in ('placed','independent'))
    d = dict(stats=stats,tests=tests,models=model,training=rows,gate=gate,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,gate,d['cpu'])


if __name__=='__main__':
    main()

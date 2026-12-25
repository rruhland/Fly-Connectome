"""CL1003. Identify pitch from views immediately before and after table motions."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

import numpy as np

from . import disk_practice as pinhole, empty_translation as scene, table_tool as table
from .flight_lessons_score import digest

ROOT = Path('artifacts/cl1003_stroke_view')
SCRIPT = Path(__file__).with_suffix('.cjs')


def commands(g,j):
    rows = table.play.read(table.source(g))['rows']
    u = [np.zeros(5)]*10
    stops = [len(u)]
    for ix in (j,j+7):
        for goal in table.commands(rows[ix]):
            delta = np.subtract(goal,u[-1])
            u.append(u[-1]+np.clip(delta,-2*table.STEP,2*table.STEP))
        u.extend([u[-1]]*12)
        stops.append(len(u))
    assert np.abs(u).max()<=3 and abs(np.diff(u,axis=0)).max()<=2*table.STEP
    return np.array(u),stops


def capture(i):
    import cv2
    from .desk_marks import black_face
    cv2.setNumThreads(1)
    start = process_time()
    g,j = divmod(i,6)
    panel = ('shifted','wide')[i%2]
    seed,rig,sensor,angle,offset = scene.configuration(100300+i,panel)
    u,stops = commands(g,j)
    args = dict(commands=u.tolist(),stops=stops,sign=(-1,1,0)[i%3],alternate=bool(g%2))
    data = json.loads(subprocess.check_output(['node',str(SCRIPT)],input=json.dumps(args).encode()))
    world = scene.flexible_desk.World(rig,seed,'empty')
    world.times[0] = -len(u)/30
    for tick,r in enumerate(data['trace'],-len(u)):
        world.advance(tick,r['steps'])
    camera = scene.camera.Stream(rig,sensor,False,seed)
    camera.background = scene.scene_vertical.wall(rig.table(),seed)
    rot = scene.unseen_mount.rotation(angle)
    def frame(t):
        f = world.sample(t)
        return replace(f,base=f.base+f.rotation@offset,rotation=f.rotation@rot,ball=None,fingers=None)
    views = []
    for end in stops:
        rows = []
        for j in range(5):
            stamp = (end-len(u)-5+j)/30
            image = camera.image(stamp,frame)
            camera.index += 1
            center,shape = black_face(image)
            if shape is None:
                continue
            slope = scene.visual_level.ellipse(shape)
            if slope is not None:
                rows.append([*center,slope,*np.sqrt(np.linalg.eigvalsh(shape))])
        views.append(rows)
    return dict(seed=seed,panel=panel,angle=angle,views=views,q=data['q'],poses=data['poses'],
                cost=scene.cost(data),cpu=process_time()-start)


def synthesize(poses,n=8192):
    """CL897 camera distribution conditioned on a measured sequence of poses."""
    rng = np.random.default_rng(1003)
    def noise(width):
        return rng.uniform(-width,width,n)
    eye = np.column_stack((.515+noise(.125),noise(.06),.164+noise(.035)))
    f = 535.+noise(65.)
    forward = pinhole.unit(np.column_stack((-np.ones(n),-eye[:,1]/eye[:,0]+noise(.065),-.11+noise(.065))))
    x = pinhole.unit(np.cross(forward,[0.,0.,1.]))
    y = np.cross(forward,x)
    roll = np.radians(noise(24.))[:,None]
    camera = np.stack([np.cos(roll)*x+np.sin(roll)*y,np.cos(roll)*y-np.sin(roll)*x,forward],axis=1)
    angle = noise(4.)
    tilt = pinhole.rotation(np.radians(angle))
    offset = np.column_stack((noise(.002),noise(.016),noise(.006)))
    offset += (rng.random(n)<.7)[:,None]*.092*(tilt[:,:,1]-[0.,1.,0.])
    radius,h = .076+noise(.001),.006+noise(.0008)
    samples = []
    for j,pose in enumerate(poses):
        normal = pose[3:]/np.linalg.norm(pose[3:])
        axis = np.cross([0.,1.,0.],normal)
        axis /= np.linalg.norm(axis)
        body = np.column_stack((axis,np.cross(normal,axis),normal))
        base = pose[:3]-poses[0,:3]
        tip = tilt[:,:,2]@body.T
        center = base+offset@body.T+h[:,None]*tip
        if j:
            center += rng.normal(0.,[.00009,.00015,.00024],(n,3))
        image = pinhole.conic(pinhole.transform(camera,center-eye),pinhole.transform(camera,tip),f,radius)
        image += rng.normal(0.,[.105,.105,.11,.09,.13],(n,5))
        samples.append(image)
    return np.stack(samples,axis=1),angle


def design(packets,ix):
    if not ix:
        return pinhole.relative(packets,True)
    result = [pinhole.relative(packets[:,[0,0,j]]) for j in ix]
    return np.column_stack([result[0],*[d[:,4:] for d in result[1:]]])


def predict(views,poses):
    packets,angles = synthesize(np.asarray(poses))
    out = {}
    for role,ix in [('static',()),('first',(1,)),('second',(2,)),('both',(1,2))]:
        if any(len(views[j])<3 for j in (0,*ix)):
            out[role] = 0.
            continue
        obs = np.array([np.median(v,axis=0) if v else np.zeros(5) for v in views])[None]
        fit = pinhole.train(design(packets,ix),angles)
        estimate = pinhole.predict(fit,design(obs,ix))[0]
        out[role] = float(np.clip(estimate,-3.,3.))
    return out


def grade(rows):
    def report(sub):
        def summary(role):
            e = np.array([abs(r['angle']-r['pred'][role]) for r in sub])
            return dict(mae=float(e.mean()),within=int(sum(e<=1)),above=int(sum(e>2)),peak=float(e.max()))
        return {role:summary(role) for role in rows[0]['pred']}
    scores = report(rows)
    b = scores['both']
    passed = b['mae']<1 and b['within']>=18 and not b['above'] and scores['wrong']['mae']>b['mae'] and all(
        b['mae']<=.9*scores[k]['mae'] for k in ('static','zero','first','second'))
    return dict(scores=scores,passed=passed,seconds=median(r['cost']['seconds'] for r in rows),
                travel=median(r['cost']['travel'] for r in rows),
                missing=sum(min(map(len,r['views']))<3 for r in rows),
                panels={k:report([r for r in rows if r['panel']==k]) for k in ('wide','shifted')})


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(capture,range(24)))
    for i,r in enumerate(rows):
        wrong = rows[(i+6)%24]
        r['pred'] = dict(predict(r['views'],r['poses']),zero=0.,wrong=predict(r['views'],wrong['poses'])['both'])
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',*scene.paths(),*[table.source(g) for g in range(4)],
             *[Path(m.__file__) for m in (table,scene,pinhole,table.play)],
             *[SCRIPT.with_name(k+'.cjs') for k in ('recall_plant','repeat_settling','recorded_motion')]}
    result = grade(rows)
    result.update(cpu=sum(r['cpu'] for r in rows)+process_time()-start,rows=rows,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['passed'],result['scores'],result['missing'],result['cpu'])


if __name__=='__main__':
    main()

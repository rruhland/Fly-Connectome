"""CL1023. Infer a local projection and a clock from the same empty movement."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
import numpy as np

from . import motion_axes as fit
from .camera_carry_score import score,load

ROOT = Path('artifacts/cl1023_camera_phase')
scene = fit.earlier.scene


def infer(q,frames):
    if len(frames)<20:
        return 50.
    # q[k] was observed before issuing command k. Candidate camera ages
    # align a frame with interpolated encoder readings, never future samples.
    q = np.asarray(q)
    stamps,x,y = np.array(frames).T
    pixels = np.column_stack([x-x.mean(),y-y.mean()])
    scores = []
    for age in range(20,81):
        tick = 30*(stamps-age/1000)
        assert tick.min()>=0 and tick.max()<=len(q)-1
        a = np.column_stack([np.interp(tick,np.arange(len(v)),v) for v in q.T])
        a -= a.mean(axis=0)
        u,s,_ = np.linalg.svd(a,full_matrices=False)
        # Use the movement's two dominant modes. Tiny residual modes include
        # quantization and transient lag, which otherwise mimic a time shift.
        residual = pixels-u[:,:2]@(u[:,:2].T@pixels)
        scores.append((np.square(residual).sum(),age))
    return min(scores)[1]


def capture(i):
    import cv2
    from .desk_marks import black_face
    cv2.setNumThreads(1)
    start = process_time()
    commands,_ = fit.commands(json.loads((fit.ROOT/'results.json').read_text())['model']['axes'],'learned')
    args = dict(commands=commands.tolist(),stops=[],sign=(1,0,-1)[i%3],alternate=bool((i//2)%2))
    tape = json.loads(subprocess.check_output(['node',str(fit.earlier.SCRIPT)],input=json.dumps(args).encode()))['trace']
    q = (np.rint(np.array([t['measured'] for t in tape])/fit.STEP)*fit.STEP).tolist()
    seed,rig,sensor,angle,offset = scene.configuration(102300+i,'wide' if i%4 in (1,2) else 'shifted')
    world = scene.flexible_desk.World(rig,seed,'empty')
    world.times[0] = 0.
    for j,r in enumerate(tape):
        world.advance(j,r['steps'])
    rot = scene.unseen_mount.rotation(angle)
    def frame(t):
        f = world.sample(t)
        return replace(f,base=f.base+f.rotation@offset,rotation=f.rotation@rot,ball=None,fingers=None)
    rng = np.random.default_rng(1023000+i)
    rows = []
    for sign in (-1,1):
        delay = 50+sign*rng.uniform(7.,20.)
        shutter = rng.uniform(.016,.041)
        stream = scene.camera.Stream(rig,replace(sensor,shutter=shutter),False,seed)
        stream.background = scene.scene_vertical.wall(rig.table(),seed)
        frames = []
        stamp = .105+rng.uniform(0,.032)
        while stamp<(len(q)-1)/30:
            stream.sensor = replace(stream.sensor,age=(delay+rng.uniform(-4.,4.))/1000)
            image = stream.image(stamp,frame)
            stream.index += 1
            center,shape = black_face(image)
            if shape is not None:
                frames.append([stamp,*map(float,center)])
            stamp += .048 if rng.random()<.1 else .032
        estimate = infer(q,frames)
        rows.append(dict(delay=delay,estimate=estimate,shutter=shutter,frames=frames))
    return dict(q=q,seed=seed,flex=bool(rig.blade_gain),rows=rows),process_time()-start


def grade(data):
    center = mean(r['estimate'] for p in data for r in p['rows'])
    def stats(part):
        rows = [r for p in part for r in p['rows']]
        spans = [b['estimate']-a['estimate'] for a,b in (p['rows'] for p in part)]
        return dict(n=len(rows),fixed=mean(abs(50-r['delay']) for r in rows),
                    shared=mean(abs(center-r['delay']) for r in rows),
                    fitted=mean(abs(r['estimate']-r['delay']) for r in rows),
                    bias=mean(r['estimate']-r['delay'] for r in rows),
                    swap=mean(abs(a['estimate']-b['delay']) for p in part for a,b in zip(p['rows'],p['rows'][::-1])),
                    ordered=sum(v>0 for v in spans),missing=sum(len(r['frames'])<20 for r in rows),
                    span_error=mean(abs(v-(p['rows'][1]['delay']-p['rows'][0]['delay'])) for v,p in zip(spans,part)))
    all_rows = stats(data)
    blades = {k:stats([r for r in data if r['flex']==f]) for k,f in [('flex',True),('rigid',False)]}
    return dict(overall=all_rows,**blades,passed=all_rows['ordered']>=10 and
                all_rows['fitted']<min(6,all_rows['fixed'],all_rows['shared']) and
                all(v['fitted']<8 for v in blades.values()))


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',fit.earlier.SCRIPT,
             *[Path(m.__file__) for m in (fit,fit.earlier,scene,scene.camera,scene.flexible_desk)]}
    old = load(fit.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    with ProcessPoolExecutor(4) as pool:
        data,cpu = zip(*pool.map(capture,range(12)))
    result = dict(data=data,summary=grade(data),cpu=sum(cpu)+process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['summary'],result['cpu'])


if __name__=='__main__':
    main()

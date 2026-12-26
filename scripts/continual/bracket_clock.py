"""CL1303. Replay the ordinary camera exposures with a visible rigid housing."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median,mean
from time import process_time
from unittest.mock import patch
import cv2
import numpy as np

from . import lag_split as previous,bracket_view as view,desk_marks
from .lag_split import audit,fork

ROOT = Path('artifacts/cl1303_bracket_clock')
DESIGN = ((-189,41,12,237),(-168,49,14,220),(-179,37,11,212),(-196,44,12,227))


def measure(data,frames):
    lever = audit.replay.motion.LEVER
    distance = [abs(u[0]-b[0])*76/b[2] for _,b,u in frames if u and b]
    if not distance:
        return {}
    # Convert estimated distance from the paddle to mm per degree.
    short = lever+np.radians(median(distance[:5]))
    result = dict(distance=median(distance[:5]))
    for name,arm in [('paddle',lever),('original',lever),('short',short),('missing',short)]:
        marks = [[b if name=='paddle' else None if name=='missing' and i%3==0 else u,None,None]
                 for i,(_,b,u) in enumerate(frames)]
        result[name] = audit.trial.measure(dict(data,marks=marks),arm)
    return result


def read(im):
    center,shape = desk_marks.black_face(im)
    face = [*map(float,center),float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))] if center is not None else None
    return face,view.detect(im,face)


def worker(g):
    start = process_time()
    cv2.setNumThreads(1)
    rows = [r for r in fork.sim.base.sim.play.read(fork.run.path(g)) if r['role']=='online' and r['level']]
    out = []
    advance = fork.run.Ball.advance
    def replay(w,i,steps):
        advance(w,i,steps)
        if i!=59 or w.kind!='drop':
            return
        r = rows[len(out)]
        assert r['contacts']==w.hits
        data = audit.replay.convert(r)
        age = audit.drop_start.SIDE[g][int(1<=r['offer']<5)]
        sensor = previous.Sensor(age=age*.001)
        stream = view.camera.Stream(w.rig,sensor,False,r['seed']+18000)
        blank = view.camera.Stream(w.rig,sensor,False,r['seed']+18000)
        negatives = []
        for j,d in enumerate(r['detections'][::4]):
            blank.index = j*4
            negatives.append(read(blank.image(d['gate']['stamp'],w.sample))[1])
        frames = []
        with view.mount(r['angle'],DESIGN[g]):
            for j,d in enumerate(r['detections']):
                stamp = d['gate']['stamp']
                im = stream.image(stamp,w.sample)
                stream.index += 1
                face,bracket = read(im)
                frames.append((stamp,face,bracket))
                if r['offer']==0 and j==10:
                    assert cv2.imwrite(str(ROOT/f'view-{g}.jpg'),im)
        out.append(dict(seed=r['seed'],group=g,age=age,negatives=negatives,frames=frames,stats=measure(data,frames)))
    with patch.object(fork.run.Ball,'advance',replay),patch.object(fork.sim,'perturb',lambda *_:()):
        fork.capture(g)
    assert len(out)==8
    print(g,sum(bool(f[2]) for r in out for f in r['frames']),flush=True)
    return out,process_time()-start


def main():
    with ProcessPoolExecutor(4) as pool:
        parts,cpu = zip(*pool.map(worker,range(4)))
    rows = sum(parts,[])
    stats = {}
    for k in ('paddle','original','short','missing'):
        covered = [r for r in rows if r['stats'].get(k)]
        def summary(items):
            if not items:
                return dict(n=0)
            e = [r['stats'][k]['ms']-r['age'] for r in items]
            return dict(n=len(e),bias=mean(e),mae=mean(map(abs,e)),
                        baseline=mean(abs(r['age']-40) for r in items))
        stats[k] = dict(all=summary(covered),rooms=[summary([r for r in covered if r['group']==g]) for g in range(4)])
        print(k,stats[k]['all'])
    src = previous.ROOT/'results.json'
    files = {Path(__file__),Path(view.__file__),Path(desk_marks.__file__),Path(previous.__file__),
             ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),*ROOT.glob('view-*.jpg')}
    result = dict(rows=rows,stats=stats,cpu=sum(cpu),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()

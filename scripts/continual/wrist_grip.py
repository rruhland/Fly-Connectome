"""CL973. Can stationary wrist appearance predict action-relevant grip on first sight?"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean,median
from time import process_time
import json
import numpy as np

from . import scene_play as scene
from .scene_play import job,sim,pilot,vision,throw,PRIOR
from .body_recheck import score

ROOT = Path('artifacts/cl973_wrist_grip')
CONDITIONS = ('same','constant','reversed')
ROLES = ('online','frozen','latest','zero')


def measure(key,angle,level,g,shift):
    from .desk_marks import black_face
    rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
    x,y,z = rig.wrist_at
    rig = replace(rig,wrist_at=(x,y+.012*(-1)**g*shift,z+.008*(-1)**(g//2)*shift))
    stream = sim.play.desk.optics.Stream(rig,sensor,True,key['seed']+210000)
    ratios = []
    with vision.ready.panel.mount(angle,level):
        w = sim.play.desk.World(rig,key['seed'],'drop')
        frame = replace(w.sample(-1.),fingers=None,ball=None)
        for i in range(5):
            image = stream.image(-1.9+i*.032,lambda t:frame)
            stream.index += 1
            _,shape = black_face(image)
            if shape is not None:
                a,b = np.sqrt(np.linalg.eigvalsh(shape))
                ratios.append(float(a/b))
    return median(ratios) if ratios else None


def gather(g):
    import cv2
    cv2.setNumThreads(1)
    t = process_time()
    slope = json.loads(PRIOR.read_text())['slope']
    train,test = [],[]
    for root,role,cases in [(pilot.panel.ROOT,'reset',[(v,None) for v in pilot.offers(g)]),
                            (scene.ROOT,'zero',scene.offers(g))]:
        rows = {r['seed']:r for r in sim.play.read(root/f'part-{g}.json.gz') if r['role']==role}
        for (key,level,angle,j),place in cases:
            if level is None:
                continue
            r = rows[key['seed']]
            assert sum(r['prefix']['origin'])==0 and r['angle']==angle and r['level']==level
            label = throw.learn(r['detections'],slope)['adjusted']
            with (scene.view(g,*place) if place else job.room.view(g)):
                same = measure(key,angle,level,g,0)
                if not place:
                    train.append(dict(seed=r['seed'],value=same,label=label))
                    continue
                assert r['lesson']['adjusted']==label
                shifted = measure(key,angle,level,g,1)
                reverse = measure(key,angle,level,g,-1) if j in (4,5) else shifted
                test.append(dict(group=g,j=j,seed=r['seed'],angle=angle,label=label,
                                 inputs=dict(same=same,constant=shifted,reversed=reverse)))
    return train,test,process_time()-t


def fit(rows):
    pairs = [(r['value'],r['label']) for r in rows if None not in (r['value'],r['label'])]
    x,y = np.array(pairs).T
    slope = float(((x-x.mean())@(y-y.mean()))/((x-x.mean())@(x-x.mean())))
    return dict(slope=slope,bias=float(y.mean()-slope*x.mean()),n=len(x))


def apply(model,rows,condition):
    errors = []
    last = 0.
    result = []
    for r in rows:
        value = r['inputs'][condition]
        pred = None if value is None else model['bias']+model['slope']*value
        calibrated = last if pred is None else pred+(mean(errors) if errors else 0.)
        result.append(dict(online=calibrated,frozen=pred or 0.,latest=last,zero=0.))
        if r['label'] is not None:
            last = r['label']
            if pred is not None:
                errors.append(last-pred)
    return result


def grade(model,rows):
    result = {}
    for c in CONDITIONS:
        pairs = []
        for g in range(4):
            seq = [r for r in rows if r['group']==g]
            assert [r['j'] for r in seq]==list(range(8))
            pairs.extend(zip(seq,apply(model,seq,c),strict=True))
        def stats(sel):
            subset = [(r,p) for r,p in pairs if sel(r)]
            out = dict(n=len(subset),missing=sum(r['inputs'][c] is None for r,p in subset))
            for k in ROLES:
                errors = [abs(r['angle']-p[k]) for r,p in subset]
                out[k] = dict(mae=mean(errors),within=sum(x<=1 for x in errors),worst=max(errors))
            return out
        all_rows = stats(lambda r:True)
        novel = stats(lambda r:r['j'] in (0,4))
        later = stats(lambda r:r['j']>0)
        result[c] = dict(all=all_rows,novel=novel,later=later,cold=stats(lambda r:r['j']==0),
                         groups=[stats(lambda r:r['group']==g) for g in range(4)],
                         predictions=[p for r,p in pairs],
                         passed=novel['online']['within']>=6 and
                                all_rows['online']['mae']<min(1.,all_rows['latest']['mae'],all_rows['zero']['mae']),
                         credit=later['online']['mae']<later['frozen']['mae'])
    return result


def main():
    t = process_time()
    files = {PRIOR,ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/continual/desk_marks.py'),
             *[Path(m.__file__) for m in (scene,vision,throw,pilot.panel,job.room,sim.play.desk.optics)]}
    for root in (scene.ROOT,pilot.panel.ROOT):
        for g in range(4):
            files.add(root/f'part-{g}.json.gz')
    with ProcessPoolExecutor(4) as pool:
        train,test,cpu = zip(*pool.map(gather,range(4)))
    train,test = sum(train,[]),sum(test,[])
    assert len(train)==24 and len(test)==32
    model = fit(train)
    results = grade(model,test)
    data = dict(train=train,test=test,model=model,results=results,cpu=sum(cpu)+process_time()-t,
                pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(model,data['cpu'])
    for c,v in results.items():
        print(c,v['passed'],v['credit'])
        for key in ('cold','novel','later','all'):
            print(key,v[key]['missing'],[(k,round(v[key][k]['mae'],2),v[key][k]['within']) for k in ROLES])


if __name__=='__main__':
    main()

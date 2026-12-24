"""CL974. Predict tilt after seeing each training blade under several translations."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean,median
from time import process_time
import json
import numpy as np

from . import wrist_grip as study
from .wrist_grip import sim,job,pilot,scene,vision,score

ROOT = Path('artifacts/cl974_wrist_invariance')
SOURCE = study.ROOT/'results.json'
VIEWS = (*study.CONDITIONS,'plus','minus')


def capture(key,level,angle,dy,dz,pitch=0):
    from .desk_marks import black_face
    base,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
    class Turned(type(base)):
        def wrist(self,frame):
            lens = super().wrist(frame)
            if not pitch:
                return lens
            x,y,z = lens.axes
            c,s = np.cos(np.radians(pitch)),np.sin(np.radians(pitch))
            return replace(lens,axes=np.stack([x,c*y+s*z,c*z-s*y]))
    x,y,z = base.wrist_at
    rig = replace(Turned(**vars(base)),wrist_at=(x,y+dy,z+dz))
    stream = sim.play.desk.optics.Stream(rig,sensor,True,key['seed']+210000)
    values = []
    with vision.ready.panel.mount(angle,level):
        w = sim.play.desk.World(rig,key['seed'],'drop')
        frame = replace(w.sample(-1.),fingers=None,ball=None)
        for i in range(5):
            image = stream.image(-1.9+i*.032,lambda t:frame)
            stream.index += 1
            center,shape = black_face(image)
            if shape is None:
                continue
            a,b = np.sqrt(np.linalg.eigvalsh(shape))
            axis = np.linalg.eigh(shape)[1][:,0]
            if axis[1]<0:
                axis = -axis
            values.append([float(a/b),float((center-np.array(image.shape[1::-1])/2)@axis)])
    return [median(v) for v in zip(*values)] if values else None


def gather(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    old = json.loads(SOURCE.read_text())
    labels = {r['seed']:r for r in old['train']+old['test']}
    train,test = [],[]
    with job.room.view(g):
        for key,level,angle,j in pilot.offers(g):
            if level is None:
                continue
            prior = labels[key['seed']]
            for y,z in [(0.,0.),*((u,v) for u in (-.010,.010) for v in (-.006,.006))]:
                value = capture(key,level,angle,y,z)
                if y==0:
                    assert (value and value[0])==prior['value']
                train.append(dict(seed=key['seed'],label=prior['label'],value=value))
    for (key,level,angle,j),place in scene.offers(g):
        if level is None:
            continue
        with scene.view(g,*place):
            def view(sign,pitch=0):
                return capture(key,level,angle,sign*.012*(-1)**g,sign*.008*(-1)**(g//2),pitch)
            move = -1 if j in (4,5) else 1
            same,constant = view(0),view(1)
            inputs = dict(same=same,constant=constant,reversed=view(-1) if move<0 else constant,
                          plus=view(move,3),minus=view(move,-3))
            r = labels[key['seed']]
            assert r['angle']==angle
            assert all((inputs[k] and inputs[k][0])==v for k,v in r['inputs'].items())
            test.append(dict(r,inputs=inputs))
    return train,test,process_time()-start


def fit(train,old):
    out = dict(original=[old['bias'],old['slope']])
    for name,n in [('shape',1),('position',2)]:
        pairs = [([1.,*r['value'][:n]],r['label']) for r in train if r['value'] and r['label'] is not None]
        x,y = zip(*pairs)
        out[name] = np.linalg.lstsq(x,y,rcond=None)[0].tolist()
    return out


def apply(rows,models,c):
    state = {k:[] for k in models}
    latest = 0.
    out = []
    for r in rows:
        values = r['inputs'][c]
        p = dict(zero=0.)
        estimates = {}
        for k,w in models.items():
            v = sum(a*b for a,b in zip(w,[1.,*values])) if values else None
            estimates[k] = v
            p[k] = v or 0.
            p[k+'_online'] = latest if v is None else v+(mean(state[k]) if state[k] else 0.)
        out.append(p)
        if r['label'] is not None:
            latest = r['label']
            for k,v in estimates.items():
                if v is not None:
                    state[k].append(latest-v)
    return out


def grade(test,models):
    predictions = {}
    for c in VIEWS:
        predictions[c] = []
        for g in range(4):
            rows = [r for r in test if r['group']==g]
            assert [r['j'] for r in rows]==list(range(8))
            predictions[c].extend(apply(rows,models,c))
    def measure(cameras,sel):
        pairs = [(r,p,c) for c in cameras for r,p in zip(test,predictions[c],strict=True) if sel(r)]
        out = dict(n=len(pairs),missing=sum(r['inputs'][c] is None for r,p,c in pairs))
        for k in pairs[0][1]:
            errors = [abs(r['angle']-p[k]) for r,p,c in pairs]
            out[k] = dict(mae=mean(errors),within=sum(x<=1 for x in errors),worst=max(errors))
        return out
    scores = {}
    for name,cams in [*((k,[k]) for k in study.CONDITIONS),('pitch',['plus','minus'])]:
        scores[name] = dict(all=measure(cams,lambda r:True),cold=measure(cams,lambda r:r['j']==0),
                            novel=measure(cams,lambda r:r['j'] in (0,4)),later=measure(cams,lambda r:r['j']>0))
    def passes(c):
        p = scores[c]
        return (p['novel']['position']['within']>=6 and
                p['all']['position']['mae']<min(p['all'][k]['mae'] for k in ('original','shape')))
    pitch = scores['pitch']
    return dict(scores=scores,predictions=predictions,translated=passes('constant') and passes('reversed'),
                rotated=pitch['novel']['position']['within']>=12 and
                        pitch['all']['position']['mae']<pitch['all']['zero']['mae'])


def main():
    start = process_time()
    old = json.loads(SOURCE.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    with ProcessPoolExecutor(4) as pool:
        train,test,cpu = zip(*pool.map(gather,range(4)))
    train,test = sum(train,[]),sum(test,[])
    assert len(train)==120 and len(test)==32
    models = fit(train,old['model'])
    data = grade(test,models)
    files = [Path(__file__),SOURCE,ROOT/'PROTOCOL.md']
    data.update(train=train,test=test,models=models,cpu=sum(cpu)+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(models,data['translated'],data['rotated'],data['cpu'])
    for c,v in data['scores'].items():
        print(c)
        for name,m in v.items():
            print(name,m['missing'],[(k,round(m[k]['mae'],2),m[k]['within']) for k in data['predictions']['same'][0]])


if __name__=='__main__':
    main()

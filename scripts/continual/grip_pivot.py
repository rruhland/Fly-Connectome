"""CL982. Relative visual feedback under translation of the blade in the grip."""
import json
import math
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np

from . import mount_recall as prior
from .mount_recall import scene,score

ROOT = Path('artifacts/cl982_grip_pivot')
SOURCE = prior.ROOT/'results.json'
ROLES = ('relative','distance','pooled','latest','original','fixed')
FLOOR = np.array([.003,1.,1.,1.,1.,1.])


def train(training):
    pairs = {True:[],False:[]}
    for i,r in enumerate(training):
        if r['x'] is None or r['y'] is None:
            continue
        for s in training[:i]:
            if s['x'] is None or s['y'] is None:
                continue
            key = s['group']//5==r['group']//5
            pairs[key].append(np.subtract([*r['x'],r['y']],[*s['x'],s['y']]))
    model = {}
    for same,name in [(True,'local'),(False,'other')]:
        # Both directions contribute equally. The mean difference is zero.
        a = np.array(pairs[same])
        cov = a.T@a/len(a)
        C = cov[:-1,:-1]+np.diag(FLOOR**2)
        model[name] = dict(n=len(a),logdet=float(np.linalg.slogdet(C)[1]),precision=np.linalg.inv(C).tolist())
        if same:
            model['slope'] = np.linalg.solve(C,cov[:-1,-1]).tolist()
    return model


def probability(model,d):
    def energy(k):
        return model[k]['logdet']+float(d@model[k]['precision']@d)
    return 1/(1+math.exp(min(600.,.5*(energy('local')-energy('other')))))


def predict(model,old,entries,x):
    fixed = prior.estimate(old,[],x,'fixed')
    result = dict.fromkeys(ROLES,fixed)
    if not x or not entries:
        return result
    result['original'] = prior.estimate(old,entries,x,'recall')
    w,y,z = [],[],[]
    for key,label in entries:
        d = np.subtract(x,key)
        w.append(probability(model,d))
        y.append(label+float(np.dot(model['slope'],d)))
        z.append(label+old['slope']*d[0])
    def blend(values):
        return float(np.average([fixed,*values],weights=[1-max(w),*w]))
    result.update(relative=blend(y),distance=blend(z),pooled=mean(y),latest=y[-1])
    return result


def displacement(angle,lever):
    a = math.radians(angle)
    return lever*(1-math.cos(a)),lever*math.sin(a)


def observations(rows):
    import cv2
    cv2.setNumThreads(1)
    out = []
    for g in range(4):
        for (key,level,angle,j),place in scene.offers(g):
            if j>=6:
                continue
            r = rows[len(out)]
            assert r['angle']==angle and r['seed']==key['seed']
            b = int(j in (2,3))
            sign = (-1)**(g+b)
            dy = .012*sign
            dz = .008*(-1)**(b+g//2)
            rng = np.random.default_rng(982000+key['seed'])
            sy,sz = rng.uniform(-.006,.006),rng.uniform(-.003,.003)
            y,z = displacement(angle,.092)
            views = {}
            for name,u,v in [('center',0,0),('pivot',y,z),('shifted',y+sy,z+sz)]:
                wrist = ((g+2*b)%4,dy+u,dz+v,2.*sign)
                with prior.view(g,key,place,wrist):
                    views[name] = prior.observe(key,level,angle)
            assert r['x']==views['center']
            out.append(dict(seed=r['seed'],group=g,j=j,angle=angle,feedback=r['y'],views=views))
    return out


def grade(model,old,rows):
    result = {}
    for name in ('center','pivot','shifted'):
        predictions = []
        for g in range(4):
            entries = []
            for r in (v for v in rows if v['group']==g):
                x = r['views'][name]
                predictions.append(predict(model,old,entries,x))
                if x and r['feedback'] is not None:
                    entries.append((x,r['feedback']))
        def measure(indices,omit=None):
            pairs = [(r,p) for r,p in zip(rows,predictions,strict=True) if r['j'] in indices and r['group']!=omit]
            out = dict(n=len(pairs),missing=sum(not r['views'][name] for r,p in pairs))
            for k in ROLES:
                err = [abs(r['angle']-p[k]) for r,p in pairs]
                out[k] = dict(mae=mean(err),within=sum(v<=1 for v in err),large=sum(v>2 for v in err),
                              worst=max(err))
            return out
        later = (1,3,4,5)
        parts = dict(all=measure(range(6)),cold=measure([0]),new=measure([0,2]),restore=measure([4]),
                     later=measure(later))
        omit = [measure(later,g) for g in range(4)]
        p = parts['later']
        check = p['relative']['large']<=p['original']['large']
        if name=='center':
            check &= p['relative']['mae']<=p['original']['mae']+.15
        else:
            check &= p['relative']['within']>=12 and all(
                v['relative']['mae']<min(v[k]['mae'] for k in ('original','fixed')) for v in [p,*omit])
        result[name] = dict(parts=parts,omit=omit,passed=check,predictions=predictions)
    return result


def main():
    start = process_time()
    old = json.loads(SOURCE.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    model = train(old['training'])
    rows = observations(old['results'])
    result = grade(model,json.loads(prior.MODEL.read_text()),rows)
    files = {SOURCE,prior.MODEL,ROOT/'PROTOCOL.md',Path(__file__),Path(prior.__file__)}
    data = dict(model=model,rows=rows,result=result,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(model['slope'],data['cpu'])
    for name,d in result.items():
        print(name,d['passed'])
        for stage in ('all','later','restore'):
            v = d['parts'][stage]
            print(stage,v['missing'],[(k,round(v[k]['mae'],2),v[k]['within'],v[k]['large']) for k in ROLES])


if __name__=='__main__':
    main()

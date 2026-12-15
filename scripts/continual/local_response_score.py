"""CL168. Later launches, pre-update predictions, retained skill and physical switches."""
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import local_response as model,impact_readout_score as source,impulse_roll
from .local_response import Response,Stroke,vectors,ROOT
from .impact_readout import digest,_write


def stats(errors):
    x = np.array(errors)
    return dict(n=len(x),median=float(np.median(x)),mean=float(x.mean()),p90=float(np.percentile(x,90)),
                first=float(np.mean(x[:5])),large=int((x>1).sum()))


def grade(rows):
    scores = {name:stats([r[name] for r in rows]) for name in rows[0]}
    baseline = min(('prior','bias','gain'),key=lambda k:scores[k]['median'])
    ref,fit = scores[baseline],scores['frozen']
    return dict(best=baseline,scores=scores,passed=fit['median']<=.9*ref['median'] and fit['mean']<=ref['mean'])


def data(d,arm):
    def stroke(i,angle=0.):
        return Stroke(vectors(arm,d['q'][i],angle),d['incoming'][i],d['velocity'][i],d['offset'][i])
    y = d['target'][:,1]
    good = np.isfinite(y).all(1)
    s = {i:stroke(i) for i in np.flatnonzero(good)}
    def select(a):
        return np.flatnonzero(good&a)
    stock = d['a']==0
    trained = Response()
    world = Response(True)
    for i in select(stock&d['first']):
        trained.update(s[i],y[i])
        world.update(s[i],y[i])
    earned = select(stock&(d['leg']>0))
    norm = np.linalg.norm
    def err(m,i):
        return float(norm(m.predict(s[i])-y[i]))
    def fixed(i):
        u = s[i]
        scalar = u.incoming+trained.xy/trained.xx*u.unit
        return dict(prior=float(norm(u.prior-y[i])),bias=float(norm(u.bias-y[i])),
                    gain=float(norm(scalar-y[i])),world=err(world,i),frozen=err(trained,i))
    out = dict(earned=grade([fixed(i) for i in earned]))
    retention = out['earned']['scores']['frozen']['median']
    for a,name in [(1,'later'),(2,'sweep')]:
        roster = {}
        panels = []
        for b in range(2):
            models = {k:deepcopy(trained) for k in ('online','wins','faults')}
            models['cold'] = Response()
            ix = select((d['a']==a)&(d['b']==b))
            probes = {k:[] for k in ('win','fault')}
            for z,i in enumerate(ix):
                u = s[i]
                last = u.prior+models['online'].last@u.frame
                roster[i] = dict(**fixed(i),last=float(norm(last-y[i])),**{k:err(v,i) for k,v in models.items()})
                j = next((j for j in ix[z+1:] if d['launch'][j]!=d['launch'][i]),None)
                if j is not None:
                    before = err(models['online'],j)
                won = d['won'][i]
                for k in ('online','cold','wins' if won else 'faults'):
                    models[k].update(u,y[i])
                if j is not None:
                    probes['win' if won else 'fault'].append(before-err(models['online'],j))
            r = grade([roster[i] for i in ix])
            r['retained'] = {k:stats([err(v,j) for j in earned]) for k,v in models.items()}
            r['probes'] = {k:dict(n=len(x),gain=sum(v>0 for v in x),loss=sum(v<0 for v in x),
                          mean=float(np.mean(x)) if x else None) for k,x in probes.items()}
            panels.append(r)
        g = grade(list(roster.values()))
        g['panels'] = panels
        g['online'] = all(g['scores']['online'][k]<g['scores']['frozen'][k] for k in ('median','mean')) and all(
                     p['retained']['online']['median']<=1.05*retention for p in panels)
        if a==2:
            g['strokes'] = {str(k):grade([r for i,r in roster.items() if d['action'][i]==k]) for k in range(3)}
        out[name] = g
    for a in (3,4):
        previous = 0.
        shifted = []
        for i in select(d['a']==a):
            u = stroke(i,previous)
            shifted.append(dict(**fixed(i),adapted=float(norm(trained.predict(u)-y[i])),
                                aligned=float(norm(u.prior-y[i])),aligned_bias=float(norm(u.bias-y[i]))))
            previous = impulse_roll.angle(arm,d['q'][i],y[i]-d['incoming'][i])
        out[f'grip{84+a}'] = grade(shifted)
    return out


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    d,_,files = source.load()
    start = process_time()
    out = data(d,body.Arm())
    cpu = process_time()-start
    files += [ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),Path(impulse_roll.__file__),
              body.MODEL,Path(body.__file__)]
    return dict(groups=out,cpu=cpu,advance=all(out[k]['passed'] for k in ('earned','later','sweep')),
                update=all(out[k]['online'] for k in ('later','sweep')),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['update'],r['cpu'])
    for k,g in r['groups'].items():
        print(k,g['passed'],{n:[round(z['median'],3),round(z['mean'],3)] for n,z in g['scores'].items()})

"""CL1627. Online ridge classifier from paired simulated hand and ball examples."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pause_match_images as scenes, release_window as window
from .pause_match_score import both

ROOT = Path('artifacts/cl1627_release_memory')
MODES = ('local','fixed','motion','rotated','example','other','wrong')


class Learner:
    def __init__(self,dim):
        self.mean = np.zeros(dim)
        self.cov = np.eye(dim)

    def update(self,x,y):
        gain = self.cov@x
        scale = gain/(1.+x@gain)
        self.mean += scale*(y-self.mean@x)
        self.cov -= np.outer(scale,gain)

    def clone(self):
        other = Learner(len(self.mean))
        other.mean[:] = self.mean
        other.cov[:] = self.cov
        return other


def vector(z,previous,rates,key):
    p = z['support']
    _,y,r = p['origin']
    prev = (previous[1]-y)/r
    down,dt = p['d'],p['age']
    base = np.array([1.,prev/3.,down/3.,dt/.15,rates['v']/1.5,rates['acceleration']/14.,
                     z['mark'][2]/r-1.]).clip(-2.,2.)
    if key=='motion':
        return base
    values = []
    for side in p['flanks']:
        if key not in side:
            return None
        a,b,c = side[key]
        values.append([a,b,b-a,c])
    hand = np.array(values).ravel()
    return np.r_[base,hand,np.outer(hand,hand)[np.triu_indices(len(hand))]]


def candidate(r):
    tracker = window.Flight()
    prev = None
    for f in r['features']:
        tracker.read(f,r['ready_stamp']==f['stamp'])
        if tracker.decided.get('motion') is not None:
            assert f['read']==tracker.decided['motion'] and prev is not None
            x = {key:vector(f,prev,tracker.trace[-1],key) for key in ('local','fixed','motion')}
            return f['read'],x
        prev = f['mark']
    return None,dict(local=None,fixed=None,motion=None)


def inputs(source,files):
    rows = []
    for i in range(8):
        file = source/f'room-{i}.json.gz'
        files.append(file)
        block = json.loads(gzip.decompress(file.read_bytes()))['rows']
        if source==scenes.ROOT:
            block = [r for r in block if r['seed']==162600+i]
        for r in block:
            t,x = candidate(r)
            y = 1 if r['release'] is not None and t is not None and t>=r['release'] else -1
            rows.append(dict(group=i,seed=r['seed'],kind=r['kind'],x=x,y=y,t=t,
                      ready=r['ready'],research=r['research'],release=r['release'],deadline=r['deadline']))
    return rows


def fit(practice,key,rotate=False):
    rows = [r for r in practice if r['x'][key] is not None]
    model = Learner(len(rows[0]['x'][key]))
    for i in range(8):
        samples = [r for r in rows if r['group']==i]
        labels = [r['y'] for r in samples]
        if rotate:
            labels = labels[-1:]+labels[:-1]
        for r,label in zip(samples,labels,strict=True):
            model.update(r['x'][key],label)
    return model


def play(base,target):
    lessons = {r['group']:r['x']['local'] for r in target if r['kind']=='gravity'}
    rows = []
    for r in target:
        scores = {}
        for mode in MODES:
            key = mode if mode in ('fixed','motion') else 'local'
            x = r['x'][key]
            if mode in ('example','other','wrong') and r['kind']=='gravity':
                continue
            m = base.get(mode,base['local']).clone()
            if mode in ('example','other','wrong'):
                item = lessons[(r['group']+int(mode=='other'))%8]
                if item is not None:
                    m.update(item,1 if mode=='wrong' else -1)
            scores[mode] = float(x@m.mean) if x is not None else None
        rows.append(dict({k:v for k,v in r.items() if k not in ('x','y')},scores=scores))
    return rows,[i for i,x in lessons.items() if x is not None]


def report(rows,key,intersect=False):
    def decide(r):
        s = r['scores'][key]
        t = r['t'] if s is not None and s>0. else None
        return both(t,r['research']) if intersect else t
    results = {k:[] for k in ('timely','late','false','silent')}
    for r in rows:
        results[window.score.grade(r,decide(r))].append([r['seed'],r['kind']])
    return dict(results,counts=[len(a) for a in results.values()],
                eligible=sum(r['scores'][key] is not None for r in rows))


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(window.__file__),Path(window.score.__file__),
             Path(scenes.__file__),Path(__file__).with_name('pause_match_score.py')]
    train = inputs(scenes.panel.ROOT,files)
    target = inputs(scenes.ROOT,files)
    assert len(train)==72 and len(target)==88
    models = {k:fit(train,'local' if k=='rotated' else k,k=='rotated') for k in MODES[:4]}
    rows,seen = play(models,target)
    stats = {}
    for name,group,modes in [('prior',rows,MODES[:4]),
                              ('assisted',[r for r in rows if r['kind']!='gravity'],MODES)]:
        stats[name] = {}
        for mode in modes:
            a,b = (report(group,mode,v) for v in (False,True))
            print(name,mode,a['counts'],a['eligible'],b['counts'])
            stats[name][mode] = dict(only=a,intersection=b)
    counts = {k:dict(Counter(r['y'] for r in train if r['x'][k] is not None)) for k in ('local','fixed','motion')}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,training=counts,groups_with_lesson=seen,stats=stats,
               weights={k:v.mean.tolist() for k,v in models.items()},cpu=process_time(),
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}),
               f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

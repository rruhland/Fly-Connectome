"""CL054. Measure signed misses with a clamp-trained body map on a new stand."""
from pathlib import Path
from time import process_time
import numpy as np

from . import ready_shoulder as rd
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl054_optical_gap')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','none','latest','frozen','reset','informed')


def samples(window,arm):
    pairs = [(j,t['x'][:3],t['q']) for j,t in enumerate(window['ticks'])
             if t['x'] is not None and t['x'][4]<-.85]
    if not pairs:
        return np.empty(0,int),np.empty((0,3))
    ix,p,q = zip(*pairs)
    return np.array(ix),np.array(p)-arm.pose(q)[:,:3]


class Sensor:
    def __init__(self,role):
        assert role in ROLES[:-1]
        self.role = role
        self.records = []

    def start(self):
        if self.role=='reset':
            self.records.clear()

    def translation(self):
        if not self.records:
            return np.zeros(3)
        return np.median(self.records,axis=0)

    def learn(self,raw,win):
        if not win or not len(raw) or self.role=='none':
            return
        if self.role=='frozen' and self.records:
            return
        if self.role=='latest':
            self.records.clear()
        self.records.append(raw[-1].copy())


def measure(ix,raw,shift):
    if not len(ix):
        return None
    gap = raw-shift
    j = int(np.argmin(np.linalg.norm(gap,axis=1)))
    return dict(tick=int(ix[j]),offset=gap[j].tolist(),shift=shift.tolist())


def observe(games,arm):
    memories = {k:Sensor(k) for k in ROLES[:-1]}
    out = []
    for i,g in enumerate(games):
        for mem in memories.values():
            mem.start()
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                ix,raw = samples(w,arm)
                estimates = {s:measure(ix,raw,m.translation()) for s,m in memories.items()}
                estimates['informed'] = measure(ix,raw,rd.live.DELTA)
                out.append(dict(i=i,j=j,k=k,n=len(ix),estimates=estimates))
                for mem in memories.values():
                    mem.learn(raw,c['legal'])
    return out


def grade(pairs,role):
    errors = []
    for r,truth in pairs:
        x = r['estimates'][role]
        if x is None:
            continue
        errors.append((x['tick']-(truth['tick']-truth['t']),x['offset'],truth['offset']))
    result = dict(n=len(pairs),seen=len(errors))
    if not errors:
        return result
    ticks,pred,actual = map(np.asarray,zip(*errors))
    err = 1000*(pred-actual)
    signs = []
    for j in range(3):
        mask = abs(actual[:,j])>=.025
        signs.append([int(((pred[:,j]*actual[:,j]>0)&mask).sum()),int(mask.sum())])
    return dict(result,signs=signs,med=np.median(abs(err),axis=0).tolist(),
                mae=np.mean(abs(err),axis=0).tolist(),ticks=float(np.median(abs(ticks))),
                euclidean=float(np.median(np.linalg.norm(err,axis=1))))


def assess(scores):
    m = scores['miss']
    c = m['carry']
    useful = (c['seen']==c['n'] and c['euclidean']<=.75*m['none']['euclidean'] and
              all(c['med'][j]<=25 and c['signs'][j][0]>=.80*c['signs'][j][1] for j in (0,2)))
    h = scores['contact']
    continuing = (useful and all(c['euclidean']<=.90*m[k]['euclidean'] for k in ('latest','frozen','reset'))
                  and h['carry']['euclidean']<=h['frozen']['euclidean'])
    return dict(useful=useful,continuing=continuing)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    source = rd.BASE/'fixed.json'
    ref = rd.ROOT/'results.json'
    paths = [PLAN,source,ref,body.MODEL,Path(body.__file__).resolve().relative_to(Path.cwd()),
             Path(__file__).resolve().relative_to(Path.cwd()),Path('scripts/continual/stand.py')]
    games = []
    for i,h in enumerate(_read(source)['files']):
        f = rd.BASE/f'fixed-{i:02}.json.gz'
        assert digest(f)==h
        games.append(_read(f))
    records = observe(games,body.Arm())
    pairs = list(zip([r for r in records if r['k']],_read(ref)['review'],strict=True))
    assert len(pairs)==21 and all(r[k]==t[k] for r,t in pairs for k in ('i','j','k'))
    misses = [(r,t) for r,t in pairs if not t['contact']]
    assert len(misses)==9 and all(not t['won'] for r,t in misses)
    groups = dict(all=pairs,first=pairs[:5],later=pairs[5:],miss=misses,
                  upper=[(r,t) for r,t in misses if t['high']],
                  contact=[(r,t) for r,t in pairs if t['contact']])
    scores = {k:{role:grade(data,role) for role in ROLES} for k,data in groups.items()}
    return dict(**assess(scores),scores=scores,records=records,pins={str(f):digest(f) for f in paths})


if __name__=='__main__':
    t = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    print(process_time()-t,d['useful'],d['continuing'])
    for label,v in d['scores'].items():
        print(label,{k:round(r['euclidean'],2) for k,r in v.items()})
        print(v['carry'])

"""CL1660. Compare cross-attempt conditioning and per-flight observations."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import arc_belief as model, return_view as view
from .paired_lift_prefix import pins

ROOT = Path('artifacts/cl1660_arc_belief')
TRAIN = [view.STREAMS[m] for m in ('trainA','trainB')]+[
    'cl1502_release_learning/online-','cl1508_release_learning/online-','cl1519_preload_play/base-']
TEST = dict(even=view.STREAMS['even'],locked=view.STREAMS['locked'],
            mixed='cl1570_settle_credit/base-',switch='cl1652_gap_transfer/carry-')


def case(seed,marks,second=None):
    a = model.anchor(marks)
    if a is None:
        return dict(seed=seed)
    k,x = a
    p = marks[k]
    j,b = model.anchor(marks[:k+1])
    np.testing.assert_array_equal(b,x)
    assert k==j and p.frame<=p.read+1.e-7
    seq = [marks[h] if h<len(marks) else None for h in range(k+1,k+7)]
    y = np.array([model.observation(p,v) for v in seq])
    return dict(seed=seed,x=x,y=y,gap=p.gap,at=p.read,dt=None if not seq[-1] else seq[-1].frame-p.frame,
                leads=[None if second is None or not v else second-v.read for v in (p,*seq[:2])])


def group(name,g,files):
    f = ROOT.parent/f'{name}{g}.json.gz'
    files.append(f)
    result = []
    for r in json.loads(gzip.decompress(f.read_bytes())):
        if r['level'] is None:
            continue
        marks,start = view.frames(r)
        second = None
        if start is not None and len(r['contacts'])>1:
            second = (r['contacts'][1]['time']-start)*1000
        result.append(case(r['seed'],marks,second))
    return result


def train():
    files = [Path(__file__),Path(model.__file__),Path(view.__file__),Path(view.lens.__file__),ROOT/'PROTOCOL.md']
    groups = [[(r['x'],r['y'].ravel()) for r in group(name,g,files) if 'x' in r]
              for name in TRAIN for g in range(4)]
    prior = model.Prior.fit(groups)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(prior=prior.serialize(),sizes=list(map(len,groups)),cpu=view.cpu.cpu(),pins=pins(files)),
                  f,allow_nan=False)
        f.write('\n')


def stream(rows,prior):
    player = model.Player(prior)
    results = []
    for case in rows:
        row = {k:v for k,v in case.items() if k not in ('x','y')}
        results.append(row)
        if 'x' not in case:
            continue
        player.begin(case['x'],case['gap'])
        row['previous'] = len(player.errors)
        row['decisions'] = []
        row['x'] = case['x'].tolist()
        row['observed'] = []
        for j,pair in enumerate(case['y']):
            if j<3:
                row['decisions'].append(player.predict())
            player.read(pair)
            row['observed'].append(pair.tolist() if np.isfinite(pair).all() else None)
        row['target'] = row['observed'][-1]
    return results


def score(rows):
    usable = [r for r in rows if r.get('target')]
    def statistics(cases,j):
        if not cases:
            return None
        z = np.array([[np.subtract(r['decisions'][j][m],r['target']) for m in model.MODES] for r in cases])
        lead = [r['leads'][j] for r in cases if r['leads'][j] is not None]
        return dict(n=len(z),matched=len(lead),early=sum(t>=4*1000/30 for t in lead),
            mae={m:t.tolist() for m,t in zip(model.MODES,np.mean(abs(z),axis=0),strict=True)})
    return dict(offers=len(rows),anchored=sum('decisions' in r for r in rows),
                labeled=len(usable),missing=sum(r.get('target') is None and 'decisions' in r for r in rows),
                all=[statistics(usable,j) for j in range(3)],
                first=[statistics([r for r in usable if not r['previous']],j) for j in range(3)],
                later=[statistics([r for r in usable if r['previous']],j) for j in range(3)])


def main():
    fit = ROOT/'fit.json'
    record = json.loads(fit.read_bytes())
    assert pins(list(map(Path,record['pins'])))==record['pins']
    prior = model.Prior(*(np.array(v) for v in record['prior'].values()))
    files = [fit,Path(__file__),Path(model.__file__)]
    desk = {}
    data = {name:[group(prefix,g,files) for g in range(4)] for name,prefix in TEST.items()}
    data['desk'] = [[case(i,m) for i,m in view.real(desk).items()]]
    rows = {name:[r for h in groups for r in stream(h,prior)] for name,groups in data.items()}
    hs = data['switch']
    assert [len(h) for h in hs]==[6]*4
    for k in ('own','changed','deleted','cold'):
        sub = []
        for g,h in enumerate(hs):
            a,b = h[:3],hs[(g+1)%4][:3]
            prefix = dict(own=a,changed=a+b,deleted=b,cold=[])[k]
            sub.extend(stream(prefix+h[3:],prior)[-3:])
        rows[k] = sub
    stats = {name:score(seq) for name,seq in rows.items()}
    for name,v in stats.items():
        print(name,v['offers'],v['anchored'],v['labeled'])
        for t in v['later']:
            if t:
                print(' '.join(k+' %.3f/%.3f'%tuple(t['mae'][k]) for k in ('frozen','reset','carry','axes','mean')))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,stats=stats,pins=pins(files),
            public=desk,cpu=view.cpu.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    train() if sys.argv[1:]==['train'] else main()

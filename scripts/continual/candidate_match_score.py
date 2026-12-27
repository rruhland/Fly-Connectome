"""CL1653. Compare correspondence before challenging the next observation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import candidate_match as model, gap_identity_score as ref

ROOT = Path('artifacts/cl1653_candidate_match')
PANELS = {'gap':ref.GAP, 'carry':Path('artifacts/cl1652_gap_transfer')}
TRAIN = Path('artifacts/cl1530_stopping_play')


def public(r):
    return ref.public(r)[0],[d['face'] for d in r['detections']]


def challenges(episode,events,rng):
    rows,_ = public(episode)
    ix = {r[0]:i for i,r in enumerate(rows)}
    out = {}
    for event in events:
        i = ix[event['stamp']]
        assert rows[i-1][2] is None and rows[i-2][0]==event['source']
        angle = rng.uniform(0,2*np.pi)
        out[i] = np.vstack([ref.SHIFTS,1.5*np.array([np.cos(angle),np.sin(angle)])])
    return out


def study(files):
    packages = []
    for g in range(4):
        f = TRAIN/f'uniform-instant-{g}.json.gz'
        files.append(f)
        packages.append(ref.load(f))
    practice = [[public(r) for r in b] for b in packages]
    seeds = [r['seed'] for b in packages for r in b]
    records = []
    grade = np.random.default_rng(165300)
    for g in range(4):
        bank = [r for j,b in enumerate(practice) if j!=g for r in b]
        initial = model.practice(bank,np.random.default_rng(165310+g))
        for name,folder in PANELS.items():
            path = folder/f'{name}-{g}.json.gz'
            check = folder/f'check-{g}.json'
            files.extend([path,check])
            history = model.Session(*initial,np.random.default_rng(165320+g))
            for r,log in zip(ref.load(path),json.loads(check.read_bytes())['rows'],strict=True):
                assert r['seed']==log['seed']
                seeds.append(r['seed'])
                events = log['events'] if name=='gap' else log['events'][name]
                shifts = challenges(r,events,grade)
                data = public(r)
                answers = history.offer(*data,shifts)
                for i,offset in shifts.items():
                    records.append(dict(panel=name,g=g,seed=r['seed'],offer=r['offer'],side=i,
                                   shifts=offset.tolist(),forecast=answers.get(i)))
    assert len(set(seeds))==len(seeds) and len(records)==36
    return records


def metrics(rows):
    selected = [r['forecast'] for r in rows if r['forecast']]
    out = dict(opportunities=len(rows),coverage=len(selected),paired=sum(v['paired'] for v in selected))
    for key in model.MODES:
        a = np.asarray([v['scores'][key] for v in selected]).reshape(-1,10)
        v = a[:,1:]-a[:,:1]
        win = ((v<0)+.5*(v==0)).sum(axis=0)
        keep = (a>=0).sum(axis=0)
        out[key] = dict(true=int(keep[0]),false=int(keep[1:9].sum()),oblique=int(keep[-1]),
                        best=int((v[:,:4]<0).all(1).sum()),wins=float(sum(win[:8])),
                        horizontal=float(win[[0,1,4,5]].sum()),vertical=float(win[[2,3,6,7]].sum()),
                        oblique_wins=float(win[-1]),by_shift=keep.tolist())
    return out


def score(rows):
    panels = {}
    for name in PANELS:
        b = [r for r in rows if r['panel']==name]
        panels[name] = dict(all=metrics(b),first=metrics([r for r in b if not r['offer']]),
            turn=metrics([r for r in b if (r['forecast'] or {}).get('turn')]),
            groups=[metrics([r for r in b if r['g']==g]) for g in range(4)])
    return panels


def main():
    start = process_time()
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),Path(ref.__file__),
             Path(model.bridge.__file__),Path(model.bridge.optics.__file__)]
    records = study(files)
    stats = score(records)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    result = dict(stats=stats,rows=records,pins=pins,cpu=process_time()-start)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    for k,v in stats.items():
        print(k,v['all'])
    print(result['cpu'])


if __name__=='__main__':
    main()

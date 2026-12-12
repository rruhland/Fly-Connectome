"""Freeze both mirror fits before reading a separate historical panel of slow arrivals."""
import hashlib
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1216_mirror_error as mirror

P = mirror.prior
ROOT = Path('artifacts/tt1217_lateral_transfer')
PLAN = ROOT/'protocol.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design():
    ROOT.mkdir(exist_ok=True)
    files = [P.ROOT/'summary.json', mirror.ROOT/'summary.json', P.model.MODEL,
             *(Path(v).resolve().relative_to(Path.cwd()) for v in
               (__file__, P.__file__, P.model.__file__, mirror.__file__))]
    base = json.loads(files[0].read_text())
    train = [Path(f) for f in base['pins'] if f.endswith('.gz') and 'tt1200_' not in f]
    assert all(base['pins'][str(f)]==digest(f) for f in train)
    test = []
    for study,role,lo,hi in [(919,'combined',12,24), (934,'early',12,24), (962,'early',12,24),
            (856,'point',0,12), (859,'carry',0,6), (864,'carry',0,12), (873,'game',0,12),
            (874,'carry',0,12), (894,'trio',0,12)]:
        folder, = Path('artifacts').glob(f'tt{study}_*')
        test.extend(folder/f'{role}-{i:02}.json.gz' for i in range(lo, hi))
    with PLAN.open('x') as f:
        json.dump(dict(train=list(map(str,train)), test=list(map(str,test)),
          pins={str(p):digest(p) for p in files+train+test},
          method='Freeze TT1216 bilateral across-face weights on all TT1215 slow attempts, also '
             'on wins only and on all before rapid games. Evaluate separately on TT919, TT934 '
             'and TT962 and the older TT856 to TT894 group, with no further fitting. Earlier '
             'controllers and known prior results. Check ID and physical launch disjointness. '
             'Estimate median absolute discrepancy of each optical label from measured ball '
             'relative to native racket at contact using the encoder-based local axis. This metric '
             'is for checking only. The arm receives no evaluator information.',
          gate='On each group require 15 percent lower average absolute signed cross-face '
             'prediction error than fitting wins only on misses. Accept at most 3 mm worse on '
             'successful returns. Also check whether the added rapid games actually help. '
             'No motor intervention or claim of improved legal returns.'),f)


def check(arm, window, hit):
    if hit is None:
        return None
    tick = 60*hit['time']-window['t']
    history = window['ticks']
    k = int(tick)
    if k<0 or k+1>=len(history):
        return None
    q = np.array(history[k]['q'])*(k+1-tick)+np.array(history[k+1]['q'])*(tick-k)
    side = np.cross(arm.pose(q)[0,3:], P.model.basis(q,*arm.sign)[0,:,9])
    return float((np.array(hit['ball'])-hit['racket'])@side*1000)


def arrivals(arm, files, ids, shots, verify):
    for path in files:
        game = P.read(Path(path))
        for j, pt in enumerate(game.get('points',[game.get('point')])):
            launch = pt['card']['id']
            key = tuple(sorted((k,v) for k,v in pt['shot'].items() if k!='id'))
            assert launch not in ids and len(key)==9 and key not in shots
            ids.add(launch)
            shots.add(key)
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if not (c.get('eligibility') or {}).get('slow'):
                    continue
                feature = P.feature(w['ticks'],10)
                label = P.intercept(arm,w['ticks'][10:])
                row = dict(study=int(path.split('/tt')[1].split('_')[0]), path=path, point=j,
                           launch=launch, leg=k, paid=c['legal'], key=feature.tolist(),
                           error=label.tolist() if label is not None else None)
                if verify:
                    row['measured'] = check(arm,w,pt['placements']['delivered'][k]['near_contact'])
                yield row


def score(rows):
    scored = [r for r in rows if r['error'] is not None]
    measured = [r for r in scored if r['measured'] is not None]
    def summary(paid):
        selected = [r for r in scored if r['paid']==paid]
        return dict(n=len(selected), **{k:float(np.mean([abs(r['error'][1]-r[k]) for r in selected]))
                    for k in ('zero','wins','before','all')})
    wins, misses = summary(True), summary(False)
    return dict(arrivals=len(rows), scored=len(scored), checked=len(measured),
         median_mm=float(np.median([abs(r['error'][1]-r['measured']) for r in measured])),
         wins=wins, misses=misses, passed=misses['all']<.85*misses['wins'] and wins['all']<=wins['wins']+3.)


def run():
    start = process_time()
    p = json.loads(PLAN.read_text())
    assert all(digest(Path(f))==h for f,h in p['pins'].items())
    ids, shots = set(), set()
    arm = P.model.Arm()
    train = list(arrivals(arm,p['train'],ids,shots,False))
    n = len(ids)
    w = dict(wins=mirror.fit(train,False), before=mirror.fit([r for r in train if r['study']<1187],True),
             all=mirror.fit(train,True))
    test = list(arrivals(arm,p['test'],ids,shots,True))
    for r in test:
        r['zero'] = 0.
        for k,v in w.items():
            r[k] = float(mirror.mirrored(r['key'])[0]@v)
    stats = dict(recent=score([r for r in test if r['study']>=919]),
                 older=score([r for r in test if r['study']<919]), pooled=score(test))
    print(w, stats, process_time()-start)
    with (ROOT/'summary.json').open('w') as f:
        json.dump(dict(protocol=digest(PLAN), starts=[n,len(ids)-n], train=len(train),
            fitted=sum(r['error'] is not None for r in train), stats=stats, rows=test,
            weights={k:v.tolist() for k,v in w.items()}, cpu=process_time()-start),f)


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()

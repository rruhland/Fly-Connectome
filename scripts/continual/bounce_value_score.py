"""CL1349. Grade camera-only feedback after prediction."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
from . import bounce_value as estimate, arc_crossing_score as prev

ROOT = Path('artifacts/cl1349_bounce_value')
PANELS = dict(long=('cl1336_changing_arm','cl1341_drift_memory/long'),
              short=('cl1339_short_follow','cl1341_drift_memory/short'),
              old=('cl1343_hand_release/online','cl1343_hand_release/vision'),
              new=('cl1346_weak_opening/online','cl1346_weak_opening/vision'))


def score(r):
    arcs = estimate.read(r['detections'])
    c = r['contacts'][1:3]
    active = [x['rise']>=.045 and x['speed']>.05 for x in c]
    return dict(seed=r['seed'],est=[x and x['rise_mm'] for x in arcs],
                actual=[1000*c[i]['rise'] if i<len(c) else None for i in (0,1)],
                power=[all(active[:i]) and len(active)>=i for i in (1,2)])


def direction(left,right,i):
    counts = dict(gain=0,loss=0,agree=0,reverse=0,equal=0,missing=0,threshold=0,conflict=0)
    for a,b in zip(left,right,strict=True):
        assert a['seed']==b['seed']
        diff = a['power'][i]-b['power'][i]
        if not diff:
            continue
        counts['gain' if diff>0 else 'loss'] += 1
        x,y = a['est'][i],b['est'][i]
        if x is None or y is None:
            counts['missing'] += 1
            continue
        delta = diff*(x-y)
        counts['agree' if delta>0 else 'reverse' if delta<0 else 'equal'] += 1
        label = diff*((x>=45)-(y>=45))
        counts['threshold'] += int(label>0)
        counts['conflict'] += int(label<0)
    return counts


def metrics(rows,i):
    all_rows = [r for group in rows.values() for r in group]
    pairs = [(r['actual'][i],r['est'][i]) for r in all_rows]
    valid = [(a,b) for a,b in pairs if a is not None and b is not None]
    return dict(n=len(pairs),actual=sum(a is not None for a,b in pairs),valid=len(valid),
                false=sum(a is None and b is not None for a,b in pairs),
                mae=mean(abs(a-b) for a,b in valid),directions={
                    name:direction(rows[name],rows[name+'_view'],i) for name in PANELS})


def main():
    start = process_time()
    src = prev.ROOT/'results.json'
    prior = json.loads(src.read_text())
    files = {Path(estimate.__file__),Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,prior['pins'])}
    rows = {}
    for name,folders in PANELS.items():
        for k,f in zip((name,name+'_view'),folders,strict=True):
            rows[k] = []
            for g in range(4):
                p = ROOT.parent/f/'initial'/f'part-{g}.json.gz'
                files.add(p)
                with gzip.open(p) as stream:
                    rows[k].extend(score(r) for r in json.load(stream) if r['level'] is not None)
            assert len(rows[k])==32
            if k in prior['rows']:
                for r,old in zip(rows[k],prior['rows'][k],strict=True):
                    assert r['seed']==old['seed']
                    x = old['view']['absolute']
                    if x:
                        assert abs(x['rise_mm']-r['est'][0])<.001
    stats = [metrics(rows,i) for i in (0,1)]
    d = dict(stats=stats,rows=rows,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                        for p in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,d['cpu'])


if __name__=='__main__':
    main()

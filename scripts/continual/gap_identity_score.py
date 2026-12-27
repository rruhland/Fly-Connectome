"""CL1651. Challenge one endpoint at a time. No simulated action changes."""
from copy import copy
import gzip
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from time import process_time

from . import gap_identity as learn, velocity_return_score as archive

ROOT = Path('artifacts/cl1651_gap_identity')
GAP = Path('artifacts/cl1649_measured_gap')
SHIFTS = [(0,0)]+[(n*x,n*y) for n in (1,2) for x,y in ((1,0),(-1,0),(0,1),(0,-1))]


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def public(r):
    frames = []
    active = False
    by_read = {}
    for j,t in enumerate(r['trace']):
        by_read[t['obs']['now']] = (j,active,t['encoder'])
        active = bool(t['choice'])
    for f in r['detections']:
        now = f['gate']['read']
        j,prior,enc = by_read[now]
        assert not f['wrist'] or f['wrist'] in r['trace'][j]['obs']['hand']
        frames.append((f['gate']['stamp'],now,f['ball'],f['wrist'],enc))
    return frames,by_read


def examine(state,f,ball,enabled):
    v = copy(state)
    v.events = []
    z = v.position(dict(stamp=f['gate']['stamp'],ball=ball,face=f['face']),
                   f['wrist'],f['gate']['read'],enabled)
    return v,z


def evaluate(before,f,active,radius):
    outcomes = []
    for sx,sy in SHIFTS:
        x,y,size = f['ball']
        candidate = [x+sx*radius,y+sy*radius,size]
        v,_ = examine(before,f,candidate,active)
        outcomes.append(bool(v.events))
    return outcomes


def cases(r,model,detector,archive_events=None):
    data,reads = public(r)
    radius,predictions = model.offer(data)
    actual = archive_events is None
    selected = {} if actual else {e['index']:e for e in archive_events if e['kind']=='pair'}
    stream = detector()
    old = None
    items = []
    samples = iter(v for t in r['trace'] for v in t['obs']['samples'])
    for i,f in enumerate(r['detections']):
        stamp,now,ball,_,_ = data[i]
        index,active,_ = reads[now]
        after,z = examine(stream,f,ball,active and actual)
        value = next(samples)
        assert bool(value)==bool(z)
        if z:
            assert all(z[k]==value[k] for k in ('y','z','vz'))
        last = i+1 == len(data) or data[i+1][1] > now
        if (actual and after.events) or (not actual and last and index in selected):
            stress = False if actual else selected.pop(index)['stress']
            before = stream
            if stress:
                before,_ = examine(old,r['detections'][i-1],None,False)
            else:
                assert data[i-1][2] is None
            passes = evaluate(before,f,active,radius)
            if actual:
                assert passes[0] and after.events[0]['prior']==data[i-2][0]
            pred = predictions.get(i,{})
            origin = data[i-2][2]
            change = ball[1]-origin[1] if origin else None
            previous = pred.get('incoming')
            turn = previous is not None and change is not None and previous*change < 0.
            hidden_turn = False
            if stress and origin:
                hidden = data[i-1][2][1]
                hidden_turn = (hidden-origin[1])*(ball[1]-hidden) < 0.
            items.append(dict(seed=r['seed'],offer=r['offer'],index=index,side=i,stamp=stamp,
                              stress=stress,turn=turn,hidden_turn=hidden_turn,actual=ball[:2],
                              radius=radius,passes=passes,prediction=pred))
        stream,old = after,stream
    assert not selected and next(samples,None) is None
    return items


def stats(rows):
    counts = {}
    for k in ('gap',*learn.METHODS):
        accepted = [0]*len(SHIFTS)
        wins = [0]*len(SHIFTS)
        comparisons = [0]*len(SHIFTS)
        available = 0
        for r in rows:
            point = r['prediction'].get('points',{}).get(k)
            if k!='gap' and point is None:
                continue
            available += 1
            x,y = r['actual']
            radius = r['radius']
            errors = [0. if point is None else dist(point,(x+sx*radius,y+sy*radius))/radius
                      for sx,sy in SHIFTS]
            for j,p in enumerate(r['passes']):
                if p and errors[j] <= 1.:
                    accepted[j] += 1
                if j and point is not None and p and r['passes'][0]:
                    comparisons[j] += 1
                    wins[j] += int(errors[0]<errors[j])
        counts[k] = dict(available=available,accepted=accepted,retained=accepted[0],
                         false=sum(accepted[1:]),wins=wins,comparisons=comparisons)
    return dict(n=len(rows),modes=counts)


def report(rows):
    groups = dict(all=rows, common=[r for r in rows if 'carry' in r['prediction'].get('points',{})],
                  turn=[r for r in rows if r['turn']],hidden_turn=[r for r in rows if r['hidden_turn']],
                  first=[r for r in rows if r['offer']==0],later=[r for r in rows if r['offer']!=0])
    for g in range(4):
        groups[f'setup{g}'] = [r for r in rows if r['group']==g]
    return {k:stats(v) for k,v in groups.items()}


def compute():
    from . import measured_gap as sim
    source = archive.ROOT/'results.json.gz'
    old = load(source)
    pins = old['pins'].copy()
    for p,h in pins.items():
        if ':' not in p:
            assert sha256(Path(p).read_bytes()).hexdigest()==h
    files = [source,ROOT/'PROTOCOL.md',GAP/'PROTOCOL.md',Path(__file__),Path(learn.__file__),
             Path(learn.optics.__file__),Path(sim.__file__),Path(archive.__file__)]
    seen = {(r['panel'],r['group'],r['seed']):r['events'] for r in old['rows']}
    output = dict(gap=[],natural=[],masked=[])
    for k,prefix in [('gap',None),*archive.PANELS.items()]:
        for g in range(4):
            p = sim.path(g) if prefix is None else Path('artifacts')/f'{prefix}{g}.json.gz'
            files.append(p)
            model = learn.Session()
            for r in load(p):
                events = None if prefix is None else seen.pop((k,g,r['seed']))
                rows = cases(r,model,sim.Gap,events)
                for item in rows:
                    target = 'gap' if prefix is None else 'masked' if item['stress'] else 'natural'
                    output[target].append(dict(panel=k,group=g,**item))
    assert not seen and len(output['natural'])==12 and len(output['masked'])==1217
    pins.update({str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
                 for f in files})
    return output,pins


def main():
    data,pins = compute()
    results = {k:report(v) for k,v in data.items()}
    log = ROOT/'events.json.gz'
    out = ROOT/'results.json'
    if log.exists():
        assert data == load(log)
    else:
        raw = json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        with log.open('xb') as f:
            f.write(gzip.compress(raw,mtime=0))
    pins[str(log)] = sha256(log.read_bytes()).hexdigest()
    if out.exists():
        original = json.loads(out.read_bytes())
        assert results == original['results'] and pins==original['pins']
    else:
        with out.open('x') as f:
            json.dump(dict(results=results,pins=pins,cpu=process_time()),f,
                      allow_nan=False,separators=(',',':'))
            f.write('\n')
    for name,groups in results.items():
        for k in ('all','common','turn','hidden_turn'):
            a = groups[k]
            print(name,k,a['n'],[(v['retained'],v['false']) for v in a['modes'].values()])
    print('CPU',process_time())


if __name__ == '__main__':
    main()

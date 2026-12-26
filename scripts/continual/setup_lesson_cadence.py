"""CL1514 follow-up. Does image travel match irregular observation stamps?"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from statistics import mean, median
import subprocess
from time import process_time

from . import setup_lesson_score as pilot
from .setup_lesson import Arc, Model

ROOT = pilot.ROOT
OUTPUT = ROOT/'cadence.json.gz'


def flank(path, key):
    """Predict middle displacement from outer displacements only."""
    x = [p[key] for p in path]
    left, right = x[1]-x[0], x[3]-x[2]
    mid = x[2]-x[1]
    pace = (left+right)/2
    return dict(left=left, right=right, predicted=pace, actual=mid,
                moving=left*right>0 and abs(pace)>=.4)


def blocks(frames):
    for i in range(2, len(frames)-1):
        path = frames[i-2:i+2]
        if any(p['gap'] is None for p in path):
            continue
        a, b, c = [1000*(q['stamp']-p['stamp']) for p,q in zip(path, path[1:])]
        if max(abs(a-32), abs(c-32)) > 1 or min(abs(b-32), abs(b-48)) > 1:
            continue
        yield dict(index=i, long=b>40, stamp=path[2]['stamp'],
                   **{k:flank(path,k) for k in ('gap','fixed','x')})


def spacing(frames):
    durations = [1000*(b['stamp']-a['stamp']) for a,b in zip(frames, frames[1:])]
    ids = [i for i,t in enumerate(durations,1) if 47 <= t <= 49]
    return dict(indices=ids, gaps=[b-a for a,b in zip(ids, ids[1:])],
                intervals=len(durations), short=sum(31<=t<=33 for t in durations))


def arm_travel(samples, stamp, now):
    t = stamp-.04
    if t<=0:
        return 0.
    for (a,x),(b,y) in zip(samples, samples[1:]):
        if a<=t<=b and b<=now+1e-8:
            return x+(y-x)*(t-a)/(b-a)
    raise ValueError('Missing encoder bracket')


def projection(frames, event, key, equal):
    """Close over the two source marks before inspecting the target."""
    indices = {r['stamp']:i for i,r in enumerate(frames)}
    i,j = [indices[s] for _,s,_ in event['source']]
    def mark(index):
        p = frames[index]
        clock = frames[j]['stamp']+(index-j)/30 if equal else p['stamp']
        return p['read'], clock, p[key]
    arc = Arc.issue(mark(i), mark(j), Model())
    scored = {}
    if 'target' in event:
        n = indices[event['target'][1]]
        assert n == j+2
        _,t,y = mark(n)
        scored['image'] = arc.gap(t)-y
        scored['long'] = any(frames[k+1]['stamp']-frames[k]['stamp']>.04 for k in range(i,n))
    if 'level' in event:
        prior = next(k for k in reversed(range(i)) if frames[k]['gap'] is not None)
        assert abs(frames[prior]['gap']-event['level'])<1e-8
        arrival = arc.when(mark(prior)[2])
        if arrival is not None and 'low' in event:
            scored['low'] = 1000*(arrival-event['low'][1])
        if arrival is not None and 'collision' in event:
            scored['hit'] = 1000*(arrival-.04-event['collision'])
    return scored


def review(frames, record):
    out = dict(id=record['id'], timing=spacing(frames), windows=list(blocks(frames)))
    for phase in ('fall','rise'):
        if phase not in record:
            continue
        scores = {}
        for key in ('gap','fixed'):
            scores[key] = {clock:projection(frames,record[phase],key,clock=='equal')
                           for clock in ('stamped','equal')}
        row = record[phase]
        for field,target in [('image','error'), ('low','low_error'), ('hit','hit_error')]:
            if target in row and row[target]:
                assert abs(scores['gap']['stamped'][field]-row[target]['frozen']) < 1e-7
        out[phase] = scores
    return out


def compare(pairs):
    if not pairs:
        return dict(n=0)
    a,b = zip(*pairs)
    gain = [abs(x)-abs(y) for x,y in pairs]
    return dict(n=len(a), stamped=mean(map(abs,a)), equal=mean(map(abs,b)),
                won=sum(d>1e-9 for d in gain), lost=sum(d< -1e-9 for d in gain),
                omitted=sum(gain)-max(gain))


def summarize(rows):
    timing = [r['timing'] for r in rows]
    gaps = [g for r in timing for g in r['gaps']]
    stats = dict(intervals=sum(t['intervals'] for t in timing), short=sum(t['short'] for t in timing),
                 long=sum(len(t['indices']) for t in timing), spacings=gaps,
                 repeat=sum(d in (12,13) for d in gaps))
    for key in ('gap','fixed','x'):
        scores = stats[key] = {}
        for group in ('long','mock'):
            for moving in (False,True):
                blocks = [w[key] for r in rows for w in r['windows'] if w['long']==(group=='long')
                          and (not moving or w[key]['moving'])]
                label = group+('_moving' if moving else '')
                errors = [(b['actual']-1.5*b['predicted'], b['actual']-b['predicted']) for b in blocks]
                scores[label] = compare(errors)
                if moving and blocks:
                    scores[label]['ratio'] = median(w['actual']/w['predicted'] for w in blocks)
        if key != 'x':
            for phase in ('fall','rise'):
                for field in ('image','low','hit'):
                    for only_long in ((True,False) if field=='image' else (False,)):
                        pairs = []
                        for r in rows:
                            if phase in r:
                                d = r[phase][key]
                                if only_long and not d['stamped'].get('long'):
                                    continue
                                if all(field in p for p in d.values()):
                                    pairs.append((d['stamped'][field],d['equal'][field]))
                        if pairs:
                            scores[phase+'_'+field+('_long' if only_long else '')] = compare(pairs)
    return stats


def recorded(pins, records):
    def load(name):
        path = pilot.bridge.lens.DESK.replace('optical.csv', name+'.csv')
        data = subprocess.check_output(['git','show',path])
        pins[path] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))
    optical, readings = load('optical'),load('readings')
    for row in records:
        samples = [(float(p['read_ms'])/1000, float(p['lift_mm'])/20)
                   for p in readings if int(p['id'])==row['id']]
        frames = []
        for p in optical:
            if int(p['id']) != row['id']:
                continue
            t, now = float(p['frame_ms'])/1000,float(p['read_ms'])/1000
            gap = float(p['gap_r']) if p['gap_r'] else None
            fixed = None if gap is None else gap+arm_travel(samples,t,now)
            frames.append(dict(stamp=t, read=now, gap=gap, fixed=fixed,
                               x=float(p['dx_r']) if gap is not None else None))
        yield review(frames,row)


def simulated(data):
    frames, held = [], []
    for d in data['detections']:
        if d['ball'] and d['face']:
            held.append(d['ball'][2])
            if len(held)==5:
                break
        else:
            held.clear()
    if len(held)!=5:
        raise ValueError('Missing held radius')
    radius = median(held)
    origin = next((d['gate']['read'] for d in data['detections'] if d['gate']['verified']),0.)
    for d in data['detections']:
        b,f = d['ball'],d['face']
        t, now = d['gate']['stamp']-origin,d['gate']['read']-origin
        y = (f[1]-b[1])/radius if b and f else None
        x = (b[0]-f[0])/radius if b and f else None
        frames.append(dict(stamp=t, read=now, gap=y, fixed=-b[1]/radius if b else None, x=x))
    return frames


def run():
    pins = {}
    for path in (ROOT/'CADENCE.md',pilot.Path(__file__),pilot.Path(pilot.__file__),pilot.Path(pilot.lesson.__file__)):
        pilot.read(path,pins)
    pilot_result = json.loads(gzip.decompress(pilot.read(pilot.OUT,pins)))
    records = pilot_result['rooms']
    results = dict(desk=list(recorded(pins,records['desk'][0]['rows'])))
    for name in ('cl1420','cl1434'):
        rows = results[name] = []
        for i,room in enumerate(records[name+'_0']):
            archive = pilot.ARCHIVE/name/'vision'/'local'/f'part-{i}.json.gz'
            data = json.loads(gzip.decompress(pilot.read(archive,pins)))
            for item, rec in zip(data,room['rows'],strict=True):
                assert item['seed']==rec['id']
                rows.append(review(simulated(item), rec))
    for path,h in pins.items():
        if path in pilot_result['pins']:
            assert pilot_result['pins'][path]==h
    stats = {k:summarize(v) for k,v in results.items()}
    stats.update(early=summarize(results['desk'][:4]),later=summarize(results['desk'][4:]))
    return dict(pins=pins,rows=results,stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    start = process_time()
    result = run()
    code = json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    if parser.parse_args().record:
        with OUTPUT.open('xb') as f:
            f.write(gzip.compress(code,mtime=0))
    elif gzip.decompress(OUTPUT.read_bytes())!=code:
        raise ValueError('Replay mismatch')
    for k,s in result['stats'].items():
        print(k,s['long'],s['repeat'],len(s['spacings']))
        for field in ('gap','fixed','x'):
            print(field,' '.join(f"{name}({z['n']})={z['stamped']:.3f}/{z['equal']:.3f}"
                         for name,z in s[field].items() if z['n']))
    print('CPU',round(process_time()-start,4))


if __name__=='__main__':
    main()

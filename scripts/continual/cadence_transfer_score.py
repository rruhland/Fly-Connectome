"""CL1520. Grade prior frames under paired exposure schedules."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

from . import cadence_transfer as motion


ROOT = Path('artifacts/cl1520_cadence_transfer')
OUTPUT = ROOT/'results.json.gz'
MODES = ('locked','uniform')
METHODS = ('cubic','simple')


def read(path, pins):
    raw = path.read_bytes()
    pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(raw).hexdigest()
    return raw


def summarize(source, truth, deadline, carry=False):
    events = [r for r in source if deadline in r['limits']]
    frames = [(r,[w for w in r['windows'] if w['received'] <= r['limits'][deadline] and w['moving']])
              for r in events]
    records = [w for _,ws in frames for w in ws]
    first_times = [ws[0]['received'] for _,ws in frames if ws]
    result = dict(cases=len(events), eligible=len(first_times), windows=len(records),
                  first_ms=1000*median(first_times) if first_times else None)
    for method in METHODS:
        choices = []
        for r,ws in frames:
            clock = motion.Clock(r['prior'][method] if carry else 0)
            first = clock.choice
            for w in ws:
                clock.observe(w,method)
                if first is None:
                    first = clock.choice
            choices.append((first,clock.choice))
        result[method] = dict(correct=sum(end==truth for _,end in choices),
                              first=sum(a==truth for a,_ in choices),
                              wrong=sum(end is not None and end!=truth for _,end in choices),
                              unknown=sum(end is None for _,end in choices),
                              displaced=sum(a==truth and end!=truth for a,end in choices),
                              votes=sum(w[method]['vote']==truth for w in records),
                              mae={k:mean(w[method][k] for w in records) for k in MODES} if records else {})
    return result


def process(frames, limits, prior, mock=False):
    events = list(motion.intervals(frames,mock))
    row = dict(windows=events,limits=limits,prior={m:c.balance for m,c in prior.items()},
               frames=len(frames),missing=sum(f.y is None for f in frames))
    for method,clock in prior.items():
        for w in events:
            clock.observe(w,method)
    return row


def fresh():
    return {key:motion.Clock() for key in METHODS}


def assigned(mode, pins):
    rows = []
    for g in range(4):
        path = ROOT.parent/'cl1514_setup_lesson'/f'active-{g}-{mode}.json.gz'
        prior = fresh()
        for r in json.loads(gzip.decompress(read(path,pins))):
            frames = [motion.Frame(d['gate']['stamp'],d['gate']['read'],d['face'][1] if d['face'] else None)
                      for d in r['detections']]
            limits = dict(ready=-1.e-9, end=frames[-1].read)
            if r['contacts']:
                limits['first'] = r['contacts'][0]['time']
            if len(r['contacts'])>1:
                limits['early'] = r['contacts'][1]['time']-.1
            record = process(frames,limits,prior)
            before = [f.y for f in frames if f.read<0 and f.y is not None]
            span = max(before)-min(before) if before else None
            rows.append(dict(record,seed=r['seed'],offer=r['offer'],ready_range_px=span))
    return rows


def empty(panel,mode):
    for item in panel['data']:
        for i, exposure in enumerate(item['rows']):
            frames = [motion.Frame(t,t,y) for t,_,y in exposure['frames']]
            yield dict(process(frames,dict(end=frames[-1].read),fresh(),mode=='uniform'),
                       seed=item['seed'],flex=item['flex'],index=i)


def run():
    pins = {}
    for path in (ROOT/'PROTOCOL.md',Path(__file__),Path(motion.__file__)):
        read(path,pins)
    archive = json.loads(read(ROOT.parent/'cl1024_body_clock'/'results.json',pins))
    rows, stats = {}, {}
    for mode in MODES:
        active = rows[mode] = assigned(mode,pins)
        for offer in (0,1,8):
            selected = [r for r in active if r['offer']==offer]
            for key in ('ready','first','early','end'):
                if any(key in r['limits'] for r in selected):
                    stats[f'{mode}-{offer}-{key}'] = summarize(selected,mode,key)
                    if offer:
                        stats[f'{mode}-{offer}-{key}-carry'] = summarize(selected,mode,key,True)
        for name in ('old','new'):
            label = f'{mode}-{name}'
            tests = rows[label] = list(empty(archive['panels'][name],mode))
            stats[label] = summarize(tests,mode,'end')
            for flex in (True,False):
                group = [r for r in tests if r['flex']==flex]
                stats[f'{label}-flex-{flex}'] = summarize(group,mode,'end')
    return dict(pins=pins,rows=rows,stats=stats)


if __name__=='__main__':
    start = process_time()
    result = run()
    code = json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()+b'\n'
    if OUTPUT.exists():
        assert gzip.decompress(OUTPUT.read_bytes())==code
    else:
        with OUTPUT.open('xb') as f:
            f.write(gzip.compress(code,mtime=0))
    for key,row in result['stats'].items():
        print(key,row['cases'],row['eligible'],row['windows'],round(row['first_ms'] or 0),
              'correct',row['cubic']['correct'],row['cubic']['wrong'],'simple',row['simple']['correct'])
    print('CPU',round(process_time()-start,4))

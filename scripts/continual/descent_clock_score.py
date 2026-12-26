"""CL1215. Test separation of image curvature and restitution on public histories."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import descent_clock as model,rise_review_score as previous
from .rise_review_score import tool,lens,source

ROOT = Path('artifacts/cl1215_descent_clock')
GAP = model.bridge.ROOT/'results.json'
PRIOR = -json.loads(GAP.read_text())['prior']
RATIO = .6591383105664117


def simulated(r):
    after = lens.sim_marks(r['detections'])
    if not after:
        return [],{}
    before = []
    for d in r['detections']:
        if d['gate']['verified']:
            start = d['gate']['read']
            break
        before.append(d)
    radius = []
    for d in before:
        if len(radius)==5:
            break
        if d['ball'] and d['face']:
            radius.append(d['ball'][2])
        else:
            radius.clear()
    marks = []
    for d in before:
        g,b,f = d['gate'],d['ball'],d['face']
        if g['read']>=start:
            continue
        x,y = ((b[0]-f[0])/median(radius),(f[1]-b[1])/median(radius)) if b and f else (None,None)
        marks.append(lens.Mark(1000*(g['stamp']-start),1000*(g['read']-start),y,x))
    evaluation = dict(lag=r['delay_ms'])
    for j,name in enumerate(('first','second')):
        if len(r['contacts'])>j:
            evaluation[name] = (r['contacts'][j]['time']-start)*1000
    opening = next((t['opening'] for t in r['trace'] if t['opening']),None)
    if opening:
        evaluation['original'] = (opening['time']-.5-start)*1000
        evaluation['at'] = (opening['at']-.5-start)*1000
    return marks+after,evaluation


def replay(stream,index,weights):
    clock = model.Clock(PRIOR,RATIO)
    rows,accepted = [],[]
    for key,marks,actual in stream:
        pair = model.prefix(marks,index)
        issued = clock.predict(pair) if pair else None
        info = tool.inspect(marks)
        row = dict(seed=key,issued=issued,evaluation=actual,state=info['state'])
        if info['state']=='in window':
            row['first'] = info['first']
            if 'interval' in info:
                row['second'] = info['first']+info['interval']
                pred = list(tool.model.replay([*accepted,info],weights))[-1]
                row['rise'] = info['first']+pred['pred']['offset']
                row['read'] = info['at']
                accepted.append(info)
        clock.update(marks,pair,info)
        rows.append(row)
    return rows


def grade(rows,target,physical=False):
    samples = []
    for row in rows:
        a = row['evaluation']
        issued = row['issued']
        truth = (a if physical else row).get(target)
        if not issued or truth is None:
            continue
        lag = a['lag'] if physical else 0
        errors = {k:abs(x[target]-lag-truth) for k,x in issued['values'].items()}
        if target=='second':
            if 'rise' in row:
                errors['rise'] = abs(row['rise']-lag-truth)
            if physical and 'original' in a:
                errors['original'] = abs(a['original']-truth)
        samples.append((truth-issued['at'],errors))
    if not samples:
        return dict(n=0)
    contrasts = {}
    for k in sorted(set().union(*(e for _,e in samples))):
        pairs = [(e[k],e['both']) for _,e in samples if k in e]
        d = [x-y for x,y in pairs]
        other,ours = map(mean,zip(*pairs))
        contrasts[k] = dict(n=len(pairs),mae=other,both=ours,wins=sum(x>0 for x in d),
                            omit=sum(d)-max(d),passed=ours<=.9*other and sum(d)>max(d))
    return dict(n=len(samples),late=sum(t<=0 for t,_ in samples),
                lead=median(t for t,_ in samples),contrasts=contrasts)


def report(rows):
    out = dict(records=rows,n=len(rows),issued=sum(bool(r['issued']) for r in rows))
    for tag,subset in [('first',[r for r in rows if r['issued'] and not r['issued']['n']]),
                       ('later',[r for r in rows if r['issued'] and r['issued']['n']])]:
        s = out[tag] = dict(low=grade(subset,'first'),return_time=grade(subset,'second'),
                       physical=grade(subset,'second',True),contact=grade(subset,'first',True))
        v = s['return_time'].get('contrasts',{})
        if tag=='later':
            out['passed'] = all(v.get(k,{}).get('passed',False) for k in ('frozen','mean'))
    return out


def main():
    start = process_time()
    refs = json.loads((previous.ROOT/'results.json').read_text())
    files = {Path(__file__),Path(model.__file__),Path(model.bridge.__file__),ROOT/'PROTOCOL.md',GAP,
             previous.ROOT/'results.json',*map(Path,refs['pins'])}
    raw = subprocess.check_output(['git','show',lens.DESK],text=True)
    assert sha256(raw.encode()).hexdigest()==json.loads(GAP.read_text())['digest']
    movements = source.margin.joints.recorded()
    durations = source.margin.review(raw,movements)
    groups = {'desk':[[(k,m,{}) for k,m in tool.return_track.read(StringIO(raw))]]}
    for key,roles in previous.SOURCES.items():
        for role in roles:
            streams = groups[key[:4]+role] = []
            for g in range(4):
                path = ROOT.parent/f'cl{key}/part-{g}.json.gz'
                assert path in files
                with gzip.open(path) as f:
                    data = [r for r in json.load(f) if r['role']==role and r['level'] is not None]
                if role=='guided':
                    assert all(r['optical_prior']==RATIO for r in data)
                streams.append([(r['seed'],*simulated(r)) for r in data])
    panels = {}
    for key,streams in groups.items():
        w = tool.weights() if key!='1199guided' else json.loads(tool.PRIOR.read_text())['panels']['guided']['weights']
        for index in (0,1):
            rows = [r for stream in streams for r in replay(stream,index,w)]
            s = panels[f'{key}-{index}'] = report(rows)
            if key=='desk':
                s['margin'] = {lag:[dict(seed=r['seed'],at=r['issued']['at'],rise=r['read'],
                   early=r['second']-lag-r['issued']['at']-durations[r['seed']]['opening'],
                   later=r['second']-lag-r['read']-durations[r['seed']]['opening'])
                   for r in rows if r['issued'] and 'second' in r] for lag in (10,40,70)}
            print(key,index,s['issued'],s['passed'],s['later']['return_time']['n'],
                  {k:round(v['mae'],1) for k,v in s['later']['return_time']['contrasts'].items()})
    data = dict(panels=panels,ratio=RATIO,g=PRIOR,cpu=process_time()-start,
                inputs={lens.DESK:sha256(raw.encode()).hexdigest(),source.margin.joints.SOURCE:sha256(movements.encode()).hexdigest()},
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()

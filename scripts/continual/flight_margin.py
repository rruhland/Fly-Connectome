"""CL1134. Diagnostic only. No hypothetical command ever reaches the player."""
from hashlib import sha256
import gzip
import json
from math import sqrt
from pathlib import Path
from statistics import median
from time import process_time
import numpy as np
from . import first_write_frontier as lin

ROOT = Path('artifacts/cl1134_flight_margin')
SOURCE = ROOT.parent/'cl1128_changed_ball'
MODES = ('nominal','wide','smooth','unsteered')


def floor(rise,ratio):
    return 1000*max(.05,(sqrt(2*9.81*.045)-ratio*rise)/(1+ratio))


def select(trace,index):
    for i,t in enumerate(trace):
        if not t['readout']:
            continue
        if index==1 and not t['effect']['n'] and t['opening']:
            return i,t['opening']
        cue = t['effect']['cue']
        if index==2 and cue and cue['n']==1:
            return i,cue
    return None


def predict(prefix,origin,cue,taps):
    v = prefix[-1]['readout']
    h = v['h']
    u = np.array([t['issued'][1:4] for t in prefix[-3:]])/lin.STEP
    args = u[1],origin/lin.STEP,u[1]-u[0],u[2]-u[1]
    center = lin.linearize(prefix,origin,taps,h)
    lin.verify(v,center)
    times = [center]+[lin.linearize(prefix,origin,taps,z) for z in (h-1,h+1) if z>0]
    return dict(tick=prefix[-1]['i'],h=h,aim=v['aim'],rise=cue['rise'],ratio=cue['ratio'],
                floor=floor(cue['rise'],cue['ratio']),requested=1000*v['demand'],
                nominal=lin.frontier([center],*args,v['aim']),wide=lin.frontier(times,*args,v['aim']),
                smooth=lin.frontier(times,*args,v['aim'],smooth=True),
                unsteered=lin.frontier(times,*args,None),samples=len(times))


def hit(c):
    return c['speed']>.05 and c['rise']>=.045


def trial(row,index,taps):
    trace = row['trace']
    result = dict(seed=row['seed'],index=index)
    read = select(trace,index)
    if read:
        j,cue = read
        result['pred'] = predict(trace[:j+1],np.array(row['prefix']['origin'][1:4]),cue,taps)
    contacts = row['contacts']
    result['second'] = len(contacts)>1 and hit(contacts[1])
    if len(contacts)>index:
        c = contacts[index]
        result.update(speed=1000*c['speed'],rise=1000*c['rise'],active=hit(c))
        if read:
            result['error_ms'] = 1000*(cue['time']-.5-c['time'])
    return result


def summary(rows):
    read = [r['pred'] for r in rows if 'pred' in r]
    def mode(k):
        d = lin.summarize([r[k] for r in read],[r['floor'] for r in read])
        return dict(d,request=sum(r[k]['free'] is not None and r[k]['free']>=r['requested'] for r in read))
    return dict(n=len(rows),read=len(read),contacts=sum('active' in r for r in rows),
                hits=sum(bool(r.get('active')) for r in rows),
                median_floor=median(r['floor'] for r in read) if read else None,
                **{k:mode(k) for k in MODES if read})


def main():
    begin = process_time()
    files = {Path(__file__),Path(lin.__file__),lin.FILTERS,ROOT/'PROTOCOL.md',SOURCE/'results.json'}
    records,stats = {},{}
    taps = lin.kernels(json.loads(lin.FILTERS.read_text()))
    for i in range(4):
        path = SOURCE/f'part-{i}.json.gz'
        files.add(path)
        for row in json.loads(gzip.decompress(path.read_bytes())):
            if row['level'] is not None and row['role'] in ('recall','shared'):
                records.setdefault(row['role'],[]).append([trial(row,j,taps) for j in (1,2)])
    for k,v in records.items():
        second,third = zip(*v)
        assert len(second)==32
        after = [r for r in third if r['second']]
        loss = [r for r in after if r.get('active') is False]
        stats[k] = dict(second=summary(second),third=summary(third),after=summary(after),loss=summary(loss),
                        pair=summary([r for r in after if r.get('active')]))
        for f,d in stats[k].items():
            print(k,f,d['n'],d['read'],d['contacts'],d['hits'],d['median_floor'],
                  [(d[m]['free']['reaches'],d[m]['issued']['reaches'],d[m]['request']) for m in MODES if d['read']])
    d = dict(records=records,stats=stats,
             viable=all(s['loss']['n'] and 2*s['loss']['wide']['free']['reaches']>=s['loss']['n'] for s in stats.values()),
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-begin)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['viable'],d['cpu'])


if __name__=='__main__':
    main()

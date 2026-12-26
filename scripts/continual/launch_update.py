"""CL1179. Check the public contact clock against the two observed speeds."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
from time import process_time
import numpy as np

from . import first_write_frontier as motor

ROOT = Path('artifacts/cl1179_launch_update')
GRAVITY = ROOT.parent/'cl666_motion_frame/results.json'
G = -json.loads(GRAVITY.read_text())['symmetric'][0][3]
FILTER = motor.kernels(json.loads(motor.FILTERS.read_text())).mean(axis=0)
SOURCES = ('cl1175_soft_mount','cl1177_opening_drive','cl1178_frame_age')


def speed(prefix,deadline):
    """m/s with no additional commands, including a partial unobserved interval."""
    t = prefix[-1]
    now = t['obs']['now']+.5
    assert now>=deadline-1.e-9 and t['readout']
    q = np.array([v['encoder'] for v in prefix])
    u = np.array([v['issued'][1:4] for v in prefix[:-1]])
    w = np.asarray(t['readout']['weights'])
    # The most recent change has already passed through coefficient zero.
    tail = (w[:,1:]*np.diff(u,axis=0)[-7:][::-1].T).sum(axis=1)
    velocity = .030*np.diff(np.vstack((q,q[-1]+tail))@motor.LEVER)
    sample = (deadline-now)*30-np.arange(len(FILTER))
    z = np.interp(sample,np.arange(len(velocity))-len(velocity)+1.5,velocity,left=0.)
    return dict(rigid=float(z[0]),tool=float(z@FILTER))


def observe(trace,number=0):
    for i,t in enumerate(trace):
        e = t['effect']
        request = e['request']
        if (not t['readout'] or e['n']!=number or not request or
                not t['opening'] or request['time']>t['obs']['now']+.5+1.e-9):
            continue
        v = speed(trace[:i+1],request['time'])
        result = dict(i=t['i'],time=request['time']-.5,v=v)
        if not number:
            o = t['opening']
            ratio = o['ratio']
            revised = result['time']-2*ratio*request['incoming']/G
            factor = 2*(1+ratio)/G
            result['forecast'] = dict(initial=o['time']-.5,updated=revised,
                                     reverse=revised-factor*v['tool'],
                                     **{k:revised+factor*x for k,x in v.items()})
        return result
    return None


def assess(r):
    a,b = (r['contacts']+[None,None])[:2]
    trace = r['trace']
    first = next((t for t in trace if t['readout']),None)
    initial = first['effect']['request']['time']-.5 if first else None
    return dict(seed=r['seed'],initial=initial,first=observe(trace),second=observe(trace,1),
                hits=[a,b],level=r['level'])


def summarize(rows):
    def grade(key,index):
        valid = [(r[key],r['hits'][index]) for r in rows if r[key] and r['hits'][index]]
        if not valid:
            return dict(n=0)
        return dict(n=len(valid),bias=median((s['time']-a['time'])*1000 for s,a in valid),
                    still=mean(abs(a['speed'])*1000 for s,a in valid),
                    **{k:mean(abs(s['v'][k]-a['speed'])*1000 for s,a in valid) for k in ('rigid','tool')})
    def errors(subset):
        if not subset:
            return dict(n=0)
        return dict(n=len(subset),**{k:mean(abs(r['first']['forecast'][k]-r['hits'][1]['time'])*1000
            for r in subset) for k in subset[0]['first']['forecast']})
    pairs = [r for r in rows if r['hits'][1] and r['first']]
    lost = [r for r in rows if r['hits'][0] and not r['hits'][1]]
    initial = [(r['initial']-r['hits'][0]['time'])*1000 for r in rows if r['initial'] and r['hits'][0]]
    return dict(first=grade('first',0),second=grade('second',1),bias=median(initial),starts=len(initial),
                lost=len(lost),lost_y=median(abs(r['hits'][0]['outgoing'][1]) for r in lost) if lost else None,
                kept_y=median(abs(r['hits'][0]['outgoing'][1]) for r in pairs) if pairs else None,
                clock=errors(pairs),up=errors([r for r in pairs if r['hits'][0]['speed']>.05]),
                other=errors([r for r in pairs if r['hits'][0]['speed']<=.05]))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(motor.__file__),motor.FILTERS,GRAVITY}
    groups = {}
    for name in SOURCES:
        for g in range(4):
            path = ROOT.parent/name/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                for r in json.load(f):
                    if r['role'] in ('wide','drive') and r['level'] is not None:
                        groups.setdefault(name[:6]+'_'+r['role'],[]).append(assess(r))
    assert len(groups)==4 and all(len(rows)==32 for rows in groups.values())
    results = {k:summarize(rows) for k,rows in groups.items()}
    passed = all(v['clock']['tool']<min(v['clock']['initial'],v['clock']['reverse'])
                 for k,v in results.items() if k.endswith('drive'))
    report = dict(groups=groups,results=results,passed=passed,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    for k,v in results.items():
        print(k,v)
    print(passed,report['cpu'])


if __name__=='__main__':
    main()

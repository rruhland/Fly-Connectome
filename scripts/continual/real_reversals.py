"""CL1312. Compare pitch command turns with subsequent encoder reversals."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from . import hold_forecast as logs
from .cross_axis import STEP

ROOT = Path('artifacts/cl1312_real_reversals')


def measure(key,time,commands,readings):
    speed = np.rint(np.diff(commands,axis=0,prepend=np.zeros((1,3)))/STEP).astype(int)
    moves = np.rint(np.diff(readings,axis=0)/STEP).astype(int)
    events = []
    for i in range(1,len(moves)):
        for j,axis in enumerate(logs.AXES):
            was,now = int(moves[i-1,j]),int(moves[i,j])
            if abs(was)<2:
                continue
            # At read i+1 only commands through i have been issued.
            turns = []
            for k in range(max(1,i-3),i+1):
                a,b = map(int,speed[k-1:k+1,j])
                if was*b<0 and a*b<0 and abs(a-b)>8:
                    turns.append(dict(interval=k,v=[a,b],inside=max(abs(a),abs(b))<=8,
                                      lag_ms=time[i+1]-time[k]))
            events.append(dict(interval=i,axis=axis,v=[was,now],reversed=was*now<0 and abs(now)>=2,
                               nearby=bool(turns),within=any(t['inside'] for t in turns),commands=turns))
    moving = abs(speed[:-1])>0
    fast = abs(speed[:-1])>8
    return dict(key=key,events=events,intervals=len(moves),moving=int(moving.sum()),fast=int(fast.sum()),
                late_moving=int(moving[1:].sum()),late_fast=int(fast[1:].sum()),peak=int(abs(speed).max()),
                dt=float(median(np.diff(time))),activation=int(fast[0].any()))


def aggregate(rows):
    events = [e for r in rows for e in r['events']]
    def counts(part):
        return dict(n=len(part),nearby=sum(e['nearby'] for e in part),within=sum(e['within'] for e in part))
    return dict(n=len(rows),dt=median(r['dt'] for r in rows),peak=max(r['peak'] for r in rows),
                turns=counts([e for e in events if e['reversed']]),
                other=counts([e for e in events if not e['reversed']]),
                **{k:sum(r[k] for r in rows) for k in ('intervals','moving','fast','late_moving','late_fast','activation')})


def simulated(path):
    with gzip.open(path) as f:
        rows = json.load(f)
    for r in rows:
        if r['role']!='online' or not r['level']:
            continue
        trace = [t for t in r['trace'] if t['started']]
        if not trace:
            continue
        stop = next((i for i,t in enumerate(trace) if t['stopped']),len(trace))
        trace = trace[:stop+5]
        time = [1000*t['obs']['now'] for t in trace]
        u = np.subtract([t['issued'][1:4] for t in trace],r['prefix']['origin'][1:4])
        yield measure(r['seed'],time,u,[t['encoder'] for t in trace])


def main():
    start = process_time()
    raw = logs.recorded()
    data = [measure(key,*zip(*tape)) for key,tape in logs.read(StringIO(raw))]
    panels = dict(earlier=data[:10],later=data[10:])
    ref = ROOT.parent/'cl1194_arm_profile/results.json'
    digest = sha256(raw.encode()).hexdigest()
    assert digest==json.loads(ref.read_text())['digest']
    assert [(int(r['key']),e['interval'],e['axis']) for r in panels['later'] for e in r['events'] if e['reversed']]==[
        (i,j,'shoulder') for i,j in [(51,8),(52,8),(53,23),(56,7),(56,23),(57,16)]]
    files = {Path(__file__),Path(logs.__file__),Path(__file__).with_name('cross_axis.py'),ref,ROOT/'PROTOCOL.md'}
    for folder in ('cl1296_sliding_switch','cl1310_soft_turn'):
        paths = [ROOT.parent/folder/f'part-{g}.json.gz' for g in range(4)]
        files.update(paths)
        panels[folder] = [s for p in paths for s in simulated(p)]
    stats = {k:aggregate(v) for k,v in panels.items()}
    d = dict(stats=stats,panels=panels,source=logs.SOURCE,digest=digest,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for k,v in stats.items():
        print(k,v)
    print(d['cpu'])


if __name__=='__main__':
    main()

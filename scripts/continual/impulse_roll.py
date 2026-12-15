"""CL073. Read a tool angle from a single observed impact, without a blade image."""
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
import numpy as np
from . import unseen_drop as job
from .unseen_drop import j,_read,_write,digest

ROOT = Path('artifacts/cl073_impulse_roll')
PLAN = ROOT/'PROTOCOL.md'


def angle(arm,q,jump):
    n = arm.pose(q)[0,3:]
    derivative = arm.tangent(q)[3:,4]
    a = np.arctan2(jump@derivative,jump@n)
    return float(np.clip((a+np.pi/2)%np.pi-np.pi/2,-.24,.24))


def estimate(arm,cam,monocular,intersection,history):
    points = []
    for t,(q,_,s) in enumerate(history[:32]):
        if s is None:
            continue
        p = monocular(cam.at(np.array(q)),SimpleNamespace(center=np.array(s[:2]),radius=s[2]))
        points.append([t,*p])
    h = np.asarray(points)
    for i in range(4,len(h)-1):
        if h[i-1,3]<=h[i,3] or (h[i+1,3]-h[i,3])*60/(h[i+1,0]-h[i,0])<=.20:
            continue
        before = h[max(0,i-7):i]
        after = h[i+1:i+8]
        if len(after)<4:
            return None
        cross = intersection(before,after,9.81)
        if cross is None:
            return None
        clock,v,w = cross
        if not 0<=clock<len(history)-1:
            return None
        k = int(clock)
        q = (1-(clock-k))*np.array(history[k][0])+(clock-k)*np.array(history[k+1][0])
        return dict(tick=float(clock),last=int(after[-1,0]),n_in=len(before),n_out=len(after),
                    estimate=angle(arm,q,w-v))
    return None


def collect():
    for slot in range(4):
        for twist in (1,2):
            for role in ('none','carry'):
                path = j.ROOT/f'{slot}-{twist}-{role}.json.gz'
                d = _read(path)
                prior = j.rig.ANGLES[d['act']] if role=='carry' else 0.
                yield path,d,float(prior),float(j.rig.ANGLES[twist]),'known_'+role
        for role in ('none','nearest','scaled'):
            path = job.ROOT/f'{slot}-{role}.json.gz'
            d = _read(path)
            yield path,d,d['amount'],job.ANGLES[slot],'new_'+role


def stats(records):
    return dict(count=len(records),seen=sum(r['impact'] is not None for r in records),
                sign=sum(r['impact'] is not None and r['after']*r['truth']>0 for r in records),
                before=float(np.median([r['old_error'] for r in records])),
                after=float(np.median([r['error'] for r in records])),
                worsened=sum(r['error']>r['old_error']+.02 for r in records))


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1061_wrist_bounce as vision
    from scripts.experimental import tt1115_rebound_error as observer,tt1065_rotary_transfer as body
    files = [PLAN,Path(__file__),body.MODEL]
    files.extend(Path(o.__file__) for o in (study,vision,observer,body,j.s.base,j,job))
    arm = body.Arm()
    groups = {}
    for path,d,before,truth,name in collect():
        files.append(path)
        actor,_ = j.s.base.setup(study,d['limits'],'three')
        impulse = estimate(arm,actor.nominal,vision.monocular,observer.intersection,d['history'])
        after = before if impulse is None else impulse['estimate']
        groups.setdefault(name,[]).append(dict(source=str(path),truth=truth,before=before,after=after,
                  old_error=abs(truth-before),error=abs(truth-after),impact=impulse))
    summary = {k:stats(g) for k,g in groups.items()}
    blind = [summary[k] for k in ('known_none','new_none')]
    warm = [summary[k] for k in ('new_nearest','new_scaled')]
    transfer = all(r['after']<.04 and 2*r['after']<=r['before'] for r in blind) and sum(
            r['count']-r['sign'] for r in blind)<=1
    replace = all(r['after']<r['before'] for r in warm) and sum(r['worsened'] for r in warm)<=1
    return dict(summary=summary,groups=groups,transfer=transfer,replace=replace,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    r = report()
    _write(ROOT/'results.json',r)
    print(r['transfer'],r['replace'],process_time()-start)
    for k,rows in r['groups'].items():
        print(k,r['summary'][k],np.round([v['after'] for v in rows],4))

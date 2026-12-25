"""CL1044. How long does the recorded movement sustain lift near the ball?"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import flex_effect as replay
from .flex_effect import load,score,run

ROOT = Path('artifacts/cl1044_lift_window')
original = replay.metrics


def window(w):
    out = original(w)
    if len(w.hits)<3:
        return out
    time = w.hits[2]['time']
    frame = w.sample(time)
    local = frame.rotation.T@(frame.ball-w.rig.face(frame))
    times = w.times
    before,after = 0.,0.
    speeds = []
    for i in range(1,len(times)):
        a,b = times[i-1]-time,times[i]-time
        left,right = max(a,-1/30),min(b,1/30)
        if right<=left:
            continue
        p,q = map(w.sample,times[i-1:i+1])
        n = q.rotation[:,2]
        delta = q.rotation@local
        dz = (w.rig.face(q)-w.rig.face(p))@n-delta@(n-p.rotation[:,2])
        v = float(1000*dz/(b-a))
        if b==0:
            assert abs(v-out['third'])<.01
        speeds.append(v)
        if v>50:
            before += min(right,0.)-min(left,0.)
            after += max(right,0.)-max(left,0.)
    assert abs(time+1/30)<=times[-1]+1e-10
    return dict(out,before=1000*before,after=1000*after,support=1000*(before+after),peak=max(speeds),
                active=bool(w.hits[1]['speed']>.05 and w.hits[1]['rise']>=.045))


def session(g):
    begin = process_time()
    with patch.object(replay,'metrics',window):
        rows = [r for m,k in ((run.source,'nearest'),(run,'startup')) for r in replay.replay(m,k,g)]
    for r in rows:
        r.update(r['flex' if r['original'] else 'rigid'])
        del r['flex'],r['rigid'],r['direct']
    return rows,process_time()-begin


def summarize(rows):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows),none=sum(r['support']==0 for r in rows),
                half=sum(r['support']>=500/30-1.e-9 for r in rows),
                **{k:median(r[k] for r in rows) for k in ('before','after','support','peak','third')})


def grade(rows):
    both = [r for r in rows if r['started'] and r.get('active')]
    groups = {'all':both}
    for f in (False,True):
        for level in (.74,.83):
            groups[f'{f}_{level}'] = [r for r in both if r['original']==f and r['level']==level]
    return dict(n=len(rows),starts=sum(r['started'] for r in rows),
                thirds=sum(r['started'] and r['third'] is not None for r in rows),
                parts={k:{label:summarize([r for r in v if r['pair']==ok])
                          for label,ok in [('won',True),('lost',False)]} for k,v in groups.items()})


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    ref = load(replay.ROOT/'results.json',files)
    files.update(map(Path,ref['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(session,range(4)))
    rows = sum(groups,[])
    result = dict(grade(rows),rows=rows,cpu=sum(cpu)+process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(grade(rows),result['cpu'])


if __name__=='__main__':
    main()

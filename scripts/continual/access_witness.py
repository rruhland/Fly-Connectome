"""CL353. Re-issue each best altered opening in the split full game."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import native_access as job,opening_drop_score as score
from .native_access import ROOT,digest,_read,_write,source,game,center


def best(r):
    return max([r['crossing']]+r['search'],key=lambda p:p['score'])


def shifted(a,w,p,t,level,u,dz):
    exchange = a.exchange
    calls = 0
    def step(*args,**kwargs):
        nonlocal calls
        if calls==t:
            a.ball[2] += dz
        calls += 1
        return exchange(*args,**kwargs)
    with patch.object(a,'exchange',step):
        events = source.branch(a,w,p,t,level,u)
    assert calls>t
    return events


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    path = ROOT/f'case-{slot}.json.gz'
    files = {Path(__file__),plan,path,body.MODEL,game.motor.BANK}
    stand = game.cap.opening.live.base.stand
    files.update(Path(k.__file__) for k in (w,w.N,w.W,far,stand,game.cap.opening,w.G.S.C.speed,body,
            job,score,source,source.study,center,game.policy,game.policy.servo))
    player = center.Player(body.Arm(),False)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for (level,p,b,_,t),r in zip(list(source.cases(files))[slot::4],data['rows'][:3],strict=True):
            assert p['card']['id']==r['launch'] and r['level']==level
            h = dict(ref=p['obs'][t][3])
            u, = job.commands(player,h,[np.array(best(r)['goal'])])
            events = [shifted(a,w,p,t,level,u,dz) for dz in (0.,-.001,.001)]
            rows.append(dict(launch=r['launch'],u=u.tolist(),events=events))
            print(slot,r['launch'],best(r)['award'],[score.outcome(e)['won'] for e in events],flush=True)
    _write(ROOT/f'full-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
